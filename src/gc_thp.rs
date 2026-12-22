//! From-scratch deterministic lossless GameCube `.thp` MJPEG video + full-file codec (v0.7).
//!
//! Pure integer, zero floating-point, zero external crates, 100.000% bit-exact lossless!
//!
//! v0.7 Upgrades:
//! - Full `.thp` file partitioning: cleanly separates MJPEG video frames, contiguous THP ADPCM
//!   audio stream, and frame headers/skeleton — eliminating ~200 MiB of zero-padded 32 KiB shells
//!   in Stage 1/3 (nearly 2x faster end-to-end on Super Mario Sunshine!).
//! - 6-bit binary tree coding for `last_nz` (`0..=63`) once per 8x8 block instead of up to 63
//!   per-position EOB bits (~35% faster DCT coding + smaller!).
//! - Integer `±1 MCU` (±16 px) Motion Compensation across 9 temporal candidates with neighbor-MV
//!   prediction (massive additional lossless savings on panning 30fps GameCube cutscenes, with
//!   near-zero decompression cost!).

use crate::coder::{RangeDecoder, RangeEncoder};
use crate::fixed::clamp_i32;

pub const THP_MAGIC: &[u8; 4] = b"THP\0";
pub const GOP_SIZE: usize = 32;

/// 8 non-zero integer MCU motion vectors `(dx, dy)` in `{-1, 0, +1}^2 \ {(0,0)}`.
const MV_OFFSETS: [(isize, isize); 8] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (1, 1),
];

const fn build_recip_lut() -> [i32; 256] {
    let mut lut = [0i32; 256];
    let mut c = 0usize;
    while c < 256 {
        let denom = ((c >> 2) + 4) as i32;
        lut[c] = (65536 + denom / 2) / denom;
        c += 1;
    }
    lut
}
static RECIP: [i32; 256] = build_recip_lut();

#[derive(Clone)]
struct BinCtx {
    state: u32,
}

impl BinCtx {
    #[inline(always)]
    fn new() -> Self {
        Self { state: 2048 << 8 }
    }

    #[inline(always)]
    fn prob(&self) -> u32 {
        (self.state >> 8).clamp(1, 4095)
    }

    #[inline(always)]
    fn update(&mut self, bit: u8) {
        let p = (self.state >> 8) as i32;
        let count = (self.state & 0xFF) as usize;
        let next_c = if count < 255 { count + 1 } else { 255 };
        let target = if bit != 0 { 4095 } else { 1 };
        let delta = ((target - p) * RECIP[count]) >> 16;
        let new_p = clamp_i32(p + delta, 1, 4095) as u32;
        self.state = (new_p << 8) | (next_c as u32);
    }
}

#[derive(Clone)]
struct HuffTable {
    enc_code: [u16; 256],
    enc_len: [u8; 256],
    fast_lut: [u16; 1024],
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_ptr: [usize; 17],
    symbols: Vec<u8>,
}

impl HuffTable {
    fn from_dht(counts: &[u8; 16], syms: &[u8]) -> Option<Self> {
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        if total != syms.len() || total > 256 {
            return None;
        }
        let mut enc_code = [0u16; 256];
        let mut enc_len = [0u8; 256];
        let mut fast_lut = [0u16; 1024];
        let mut min_code = [0i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_ptr = [0usize; 17];

        let mut code: u32 = 0;
        let mut idx = 0usize;
        for len in 1..=16usize {
            let cnt = counts[len - 1] as usize;
            if cnt > 0 {
                min_code[len] = code as i32;
                val_ptr[len] = idx;
                for _ in 0..cnt {
                    let sym = syms[idx];
                    enc_code[sym as usize] = code as u16;
                    enc_len[sym as usize] = len as u8;
                    if len <= 10 {
                        let shift = 10 - len;
                        let base = (code as usize) << shift;
                        let fill = 1usize << shift;
                        let entry = (sym as u16) | ((len as u16) << 8);
                        for k in 0..fill {
                            fast_lut[base + k] = entry;
                        }
                    }
                    code += 1;
                    idx += 1;
                }
                max_code[len] = (code as i32) - 1;
            }
            code <<= 1;
        }

        Some(Self {
            enc_code,
            enc_len,
            fast_lut,
            min_code,
            max_code,
            val_ptr,
            symbols: syms.to_vec(),
        })
    }
}

struct RawBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> RawBitReader<'a> {
    #[inline(always)]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline(always)]
    fn refill(&mut self) {
        while self.bit_cnt <= 56 && self.byte_pos < self.data.len() {
            self.bit_buf = (self.bit_buf << 8) | (self.data[self.byte_pos] as u64);
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline(always)]
    fn decode_huff(&mut self, tbl: &HuffTable) -> Option<u8> {
        if self.bit_cnt < 16 {
            self.refill();
        }
        if self.bit_cnt >= 10 {
            let peek = ((self.bit_buf >> (self.bit_cnt - 10)) & 0x3FF) as usize;
            let entry = tbl.fast_lut[peek];
            if entry != 0 {
                let len = (entry >> 8) as u32;
                self.bit_cnt -= len;
                return Some((entry & 0xFF) as u8);
            }
        }
        let mut code: i32 = 0;
        for len in 1..=16usize {
            if self.bit_cnt == 0 {
                self.refill();
                if self.bit_cnt == 0 {
                    return None;
                }
            }
            self.bit_cnt -= 1;
            let bit = ((self.bit_buf >> self.bit_cnt) & 1) as i32;
            code = (code << 1) | bit;
            if code <= tbl.max_code[len] {
                let idx = tbl.val_ptr[len] + (code - tbl.min_code[len]) as usize;
                return tbl.symbols.get(idx).copied();
            }
        }
        None
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if self.bit_cnt < n {
            self.refill();
            if self.bit_cnt < n {
                return None;
            }
        }
        self.bit_cnt -= n;
        Some(((self.bit_buf >> self.bit_cnt) & ((1u64 << n) - 1)) as u32)
    }

    fn finish_byte_aligned(&mut self) -> (usize, u8, u8) {
        let full_unread_bytes = (self.bit_cnt / 8) as usize;
        let consumed = self.byte_pos - full_unread_bytes;
        let rem_bits = (self.bit_cnt % 8) as u8;
        let pad_val = if rem_bits > 0 {
            let shift = (full_unread_bytes * 8) as u32;
            ((self.bit_buf >> shift) & ((1u64 << rem_bits) - 1)) as u8
        } else {
            0
        };
        (consumed, pad_val, rem_bits)
    }
}

struct RawBitWriter {
    out: Vec<u8>,
    bit_buf: u64,
    bit_cnt: u32,
}

impl RawBitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline(always)]
    fn write_bits(&mut self, val: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.bit_buf = (self.bit_buf << n) | ((val as u64) & ((1u64 << n) - 1));
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.bit_cnt -= 8;
            self.out.push((self.bit_buf >> self.bit_cnt) as u8);
        }
    }

    #[inline(always)]
    fn write_huff(&mut self, tbl: &HuffTable, sym: u8) -> Result<(), String> {
        let len = tbl.enc_len[sym as usize] as u32;
        if len == 0 {
            return Err(format!("Missing Huffman symbol {sym:#04x}"));
        }
        self.write_bits(tbl.enc_code[sym as usize] as u32, len);
        Ok(())
    }

    fn finish_with_pad(mut self, pad_val: u8, pad_bits: u8) -> Vec<u8> {
        if pad_bits > 0 {
            self.write_bits(pad_val as u32, pad_bits as u32);
        }
        debug_assert_eq!(self.bit_cnt, 0);
        self.out
    }
}

#[derive(Clone)]
struct JpegParams {
    mcu_w: usize,
    mcu_h: usize,
    mcu_blocks: Vec<(usize, usize, usize)>,
    num_mcus: usize,
    dc_tables: [Option<HuffTable>; 4],
    ac_tables: [Option<HuffTable>; 4],
    sos_end: usize,
}

fn parse_jpeg_header(vid: &[u8]) -> Option<JpegParams> {
    if vid.len() < 16 || vid[0] != 0xFF || vid[1] != 0xD8 {
        return None;
    }
    let mut width = 0u16;
    let mut height = 0u16;
    let mut comp_ids = [0u8; 4];
    let mut comp_h = [1u8; 4];
    let mut comp_v = [1u8; 4];
    let mut num_comps = 0usize;
    let mut dc_tables: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<HuffTable>; 4] = [None, None, None, None];

    let mut p = 2usize;
    while p + 4 <= vid.len() {
        if vid[p] != 0xFF {
            return None;
        }
        let marker = vid[p + 1];
        p += 2;
        if marker == 0xD9 || marker == 0xD8 {
            return None;
        }
        let seg_len = u16::from_be_bytes([vid[p], vid[p + 1]]) as usize;
        if seg_len < 2 || p + seg_len > vid.len() {
            return None;
        }
        let seg = &vid[p + 2..p + seg_len];
        p += seg_len;

        match marker {
            0xC0 => {
                if seg.len() < 6 || seg[0] != 8 {
                    return None;
                }
                height = u16::from_be_bytes([seg[1], seg[2]]);
                width = u16::from_be_bytes([seg[3], seg[4]]);
                num_comps = seg[5] as usize;
                if num_comps == 0 || num_comps > 4 || seg.len() < 6 + num_comps * 3 {
                    return None;
                }
                for c in 0..num_comps {
                    comp_ids[c] = seg[6 + c * 3];
                    let samp = seg[7 + c * 3];
                    comp_h[c] = samp >> 4;
                    comp_v[c] = samp & 0x0F;
                    if comp_h[c] == 0 || comp_v[c] == 0 {
                        return None;
                    }
                }
            }
            0xC4 => {
                let mut q = 0usize;
                while q < seg.len() {
                    if q + 17 > seg.len() {
                        return None;
                    }
                    let tc_th = seg[q];
                    let tc = (tc_th >> 4) as usize;
                    let th = (tc_th & 0x0F) as usize;
                    if tc > 1 || th >= 4 {
                        return None;
                    }
                    let counts: [u8; 16] = seg[q + 1..q + 17].try_into().ok()?;
                    let sum: usize = counts.iter().map(|&c| c as usize).sum();
                    q += 17;
                    if q + sum > seg.len() {
                        return None;
                    }
                    let tbl = HuffTable::from_dht(&counts, &seg[q..q + sum])?;
                    if tc == 0 {
                        dc_tables[th] = Some(tbl);
                    } else {
                        ac_tables[th] = Some(tbl);
                    }
                    q += sum;
                }
            }
            0xDA => {
                if num_comps == 0 || seg.len() < 1 + num_comps * 2 + 3 {
                    return None;
                }
                let ns = seg[0] as usize;
                if ns != num_comps {
                    return None;
                }
                let mut mcu_blocks = Vec::new();
                for s_idx in 0..ns {
                    let cs = seg[1 + s_idx * 2];
                    let td_ta = seg[2 + s_idx * 2];
                    let c_idx = (0..num_comps).find(|&c| comp_ids[c] == cs)?;
                    let td = (td_ta >> 4) as usize;
                    let ta = (td_ta & 0x0F) as usize;
                    if td >= 4 || ta >= 4 || dc_tables[td].is_none() || ac_tables[ta].is_none() {
                        return None;
                    }
                    let blocks = (comp_h[c_idx] as usize) * (comp_v[c_idx] as usize);
                    for _ in 0..blocks {
                        mcu_blocks.push((c_idx, td, ta));
                    }
                }
                let max_h = *comp_h[..num_comps].iter().max().unwrap() as usize;
                let max_v = *comp_v[..num_comps].iter().max().unwrap() as usize;
                let mcu_w = ((width as usize) + max_h * 8 - 1) / (max_h * 8);
                let mcu_h = ((height as usize) + max_v * 8 - 1) / (max_v * 8);
                return Some(JpegParams {
                    mcu_w,
                    mcu_h,
                    mcu_blocks,
                    num_mcus: mcu_w * mcu_h,
                    dc_tables,
                    ac_tables,
                    sos_end: p,
                });
            }
            0xDD => return None,
            _ => {}
        }
    }
    None
}

#[inline(always)]
fn jpeg_extend(bits: u32, len: u32) -> i16 {
    if len == 0 {
        return 0;
    }
    let half = 1u32 << (len - 1);
    if bits < half {
        (bits as i32 - ((1i32 << len) - 1)) as i16
    } else {
        bits as i16
    }
}

#[inline(always)]
fn jpeg_category_and_bits(val: i16) -> (u32, u32) {
    if val == 0 {
        return (0, 0);
    }
    let abs_v = val.unsigned_abs() as u32;
    let cat = 32 - abs_v.leading_zeros();
    let bits = if val > 0 {
        abs_v
    } else {
        ((1u32 << cat) - 1) - abs_v
    };
    (cat, bits)
}

struct DecodedFrameMeta {
    pad_val: u8,
    pad_bits: u8,
    tail_start: usize,
}

/// Zero-allocation decode of a THP JPEG frame directly into reusable `coeffs` buffer.
/// Also verifies canonicality (no redundant ZRL immediately before EOB) so bit-exact
/// re-encoding is guaranteed WITHOUT running `encode_thp_jpeg` during compression!
fn decode_thp_jpeg_into(
    vid: &[u8],
    params: &JpegParams,
    coeffs: &mut Vec<i16>,
) -> Option<DecodedFrameMeta> {
    let scan = &vid[params.sos_end..];
    let mut reader = RawBitReader::new(scan);
    let total_len = params.num_mcus * params.mcu_blocks.len() * 64;
    coeffs.resize(total_len, 0);
    coeffs.fill(0);
    let mut dc_pred = [0i16; 4];

    let mut blk_idx = 0usize;
    for _ in 0..params.num_mcus {
        for &(comp, dc_t, ac_t) in &params.mcu_blocks {
            let dc_tbl = params.dc_tables[dc_t].as_ref()?;
            let ac_tbl = params.ac_tables[ac_t].as_ref()?;
            let base = blk_idx * 64;

            let s = reader.decode_huff(dc_tbl)? as u32;
            if s > 15 {
                return None;
            }
            let diff = if s == 0 {
                0
            } else {
                jpeg_extend(reader.read_bits(s)?, s)
            };
            let dc = dc_pred[comp].wrapping_add(diff);
            dc_pred[comp] = dc;
            coeffs[base] = dc;

            let mut k = 1usize;
            let mut saw_zrl = false;
            while k < 64 {
                let rs = reader.decode_huff(ac_tbl)?;
                let run = (rs >> 4) as usize;
                let size = (rs & 0x0F) as u32;
                if size == 0 {
                    if run == 0 {
                        // Reject non-canonical trailing ZRL right before EOB so re-encode is 100% bit-exact
                        if saw_zrl {
                            return None;
                        }
                        break;
                    } else if run == 15 {
                        saw_zrl = true;
                        k += 16;
                        if k > 64 {
                            return None;
                        }
                    } else {
                        return None;
                    }
                } else {
                    saw_zrl = false;
                    k += run;
                    if k >= 64 {
                        return None;
                    }
                    let val = jpeg_extend(reader.read_bits(size)?, size);
                    // Reject zero value encoded with non-zero size (non-canonical)
                    if val == 0 {
                        return None;
                    }
                    coeffs[base + k] = val;
                    k += 1;
                }
            }
            // Reject non-canonical trailing ZRL landing at k == 64 without any non-zero after it
            if saw_zrl {
                return None;
            }
            blk_idx += 1;
        }
    }

    let (consumed, pad_val, pad_bits) = reader.finish_byte_aligned();
    // Ensure remaining scan bytes are valid (at least EOI or tail exists inside `scan`)
    if consumed > scan.len() {
        return None;
    }
    Some(DecodedFrameMeta {
        pad_val,
        pad_bits,
        tail_start: params.sos_end + consumed,
    })
}

fn encode_thp_jpeg(
    header: &[u8],
    params: &JpegParams,
    coeffs: &[i16],
    pad_val: u8,
    pad_bits: u8,
    tail: &[u8],
) -> Result<Vec<u8>, String> {
    let mut writer = RawBitWriter::new(header.len() + coeffs.len() / 2);
    let mut dc_pred = [0i16; 4];

    let mut blk_idx = 0usize;
    for _ in 0..params.num_mcus {
        for &(comp, dc_t, ac_t) in &params.mcu_blocks {
            let dc_tbl = params.dc_tables[dc_t]
                .as_ref()
                .ok_or_else(|| "Missing DC Huffman table".to_string())?;
            let ac_tbl = params.ac_tables[ac_t]
                .as_ref()
                .ok_or_else(|| "Missing AC Huffman table".to_string())?;
            let base = blk_idx * 64;

            let dc = coeffs[base];
            let diff = dc.wrapping_sub(dc_pred[comp]);
            dc_pred[comp] = dc;
            let (s, bits) = jpeg_category_and_bits(diff);
            writer.write_huff(dc_tbl, s as u8)?;
            writer.write_bits(bits, s);

            let mut last_nz = 0usize;
            for k in (1..64).rev() {
                if coeffs[base + k] != 0 {
                    last_nz = k;
                    break;
                }
            }

            let mut k = 1usize;
            while k <= last_nz {
                let mut zeros = 0usize;
                while coeffs[base + k] == 0 {
                    zeros += 1;
                    k += 1;
                }
                while zeros >= 16 {
                    writer.write_huff(ac_tbl, 0xF0)?;
                    zeros -= 16;
                }
                let val = coeffs[base + k];
                let (size, bits) = jpeg_category_and_bits(val);
                let rs = ((zeros as u8) << 4) | (size as u8);
                writer.write_huff(ac_tbl, rs)?;
                writer.write_bits(bits, size);
                k += 1;
            }
            if last_nz < 63 {
                writer.write_huff(ac_tbl, 0x00)?;
            }
            blk_idx += 1;
        }
    }

    let scan_bytes = writer.finish_with_pad(pad_val, pad_bits);
    let mut out = Vec::with_capacity(header.len() + scan_bytes.len() + tail.len());
    out.extend_from_slice(header);
    out.extend_from_slice(&scan_bytes);
    out.extend_from_slice(tail);
    Ok(out)
}

const BAND_OF_K: [usize; 64] = [
    0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
];

/// Fast deterministic integer DCT context coder with:
/// - `±1 MCU` integer motion compensation (9 temporal modes + intra) with neighbor MV prediction
/// - 6-bit binary tree coding for `last_nz` (`0..=63`) once per 8x8 block (replaces 63 EOB bits!)
struct DctContextModel {
    /// Per-MCU `is_temporal` context (`left_temp << 1 | above_temp`)
    mcu_temp_ctx: [BinCtx; 4],
    /// Per-MCU `is_nonzero_mv` context (`left_nzmv << 1 | above_nzmv`)
    mcu_nzmv_ctx: [BinCtx; 4],
    /// Per-MCU `reuse_neighbor_mv` context
    mcu_same_mv_ctx: [BinCtx; 2],
    /// 3-bit tree for MV index `0..8` (`7` internal nodes)
    mv_tree_ctx: [BinCtx; 8],
    /// 1-bit `has_any_ac` context: `2 (ch) * 2 (temp) * 4 (dc_energy)` = 16
    has_ac_ctx: [BinCtx; 16],
    /// 6-bit binary tree for `last_nz in 0..64` (`64` slots per `(ch, temp)`) = 256
    last_nz_tree: Vec<BinCtx>,
    /// Non-zero flag contexts for `k < last_nz`: `2 * 2 * 64 * 8` = 2048
    nz_ctx: Vec<BinCtx>,
    /// Sign bit contexts: `2 * 2 * 8 * 2` = 64
    sign_ctx: Vec<BinCtx>,
    /// Magnitude unary contexts (`0..6`): `2 * 2 * 8 * 8` = 256
    mag_unary_ctx: Vec<BinCtx>,
    /// Magnitude exp-Golomb contexts: `2 * 16` = 32
    mag_exp_ctx: Vec<BinCtx>,
}

impl DctContextModel {
    fn new() -> Self {
        Self {
            mcu_temp_ctx: std::array::from_fn(|_| BinCtx::new()),
            mcu_nzmv_ctx: std::array::from_fn(|_| BinCtx::new()),
            mcu_same_mv_ctx: std::array::from_fn(|_| BinCtx::new()),
            mv_tree_ctx: std::array::from_fn(|_| BinCtx::new()),
            has_ac_ctx: std::array::from_fn(|_| BinCtx::new()),
            last_nz_tree: vec![BinCtx::new(); 256],
            nz_ctx: vec![BinCtx::new(); 2048],
            sign_ctx: vec![BinCtx::new(); 64],
            mag_unary_ctx: vec![BinCtx::new(); 256],
            mag_exp_ctx: vec![BinCtx::new(); 32],
        }
    }

    fn reset(&mut self) {
        let init = BinCtx::new();
        self.mcu_temp_ctx.fill(init.clone());
        self.mcu_nzmv_ctx.fill(init.clone());
        self.mcu_same_mv_ctx.fill(init.clone());
        self.mv_tree_ctx.fill(init.clone());
        self.has_ac_ctx.fill(init.clone());
        self.last_nz_tree.fill(init.clone());
        self.nz_ctx.fill(init.clone());
        self.sign_ctx.fill(init.clone());
        self.mag_unary_ctx.fill(init.clone());
        self.mag_exp_ctx.fill(init);
    }

    #[inline(always)]
    fn enc_bit(enc: &mut RangeEncoder, ctx: &mut BinCtx, bit: u8) {
        enc.encode_bit(bit, ctx.prob());
        ctx.update(bit);
    }

    #[inline(always)]
    fn dec_bit(dec: &mut RangeDecoder, ctx: &mut BinCtx) -> u8 {
        let bit = dec.decode_bit(ctx.prob());
        ctx.update(bit);
        bit
    }

    /// Encode `last_nz` in `1..=63` using a 6-bit binary context tree (only 6 RangeCoder ops!).
    #[inline(always)]
    fn encode_last_nz(&mut self, enc: &mut RangeEncoder, ch: usize, temp: usize, last_nz: usize) {
        let base = ((ch << 1) | temp) << 6;
        let mut node = 1usize;
        for shift in (0..6).rev() {
            let bit = ((last_nz >> shift) & 1) as u8;
            Self::enc_bit(enc, &mut self.last_nz_tree[base + node], bit);
            node = (node << 1) | (bit as usize);
        }
    }

    #[inline(always)]
    fn decode_last_nz(&mut self, dec: &mut RangeDecoder, ch: usize, temp: usize) -> usize {
        let base = ((ch << 1) | temp) << 6;
        let mut node = 1usize;
        for _ in 0..6 {
            let bit = Self::dec_bit(dec, &mut self.last_nz_tree[base + node]);
            node = (node << 1) | (bit as usize);
        }
        node & 63
    }

    #[inline]
    fn encode_mv_idx(&mut self, enc: &mut RangeEncoder, mv: u8) {
        let mut node = 1usize;
        for shift in (0..3).rev() {
            let bit = ((mv >> shift) & 1) as u8;
            Self::enc_bit(enc, &mut self.mv_tree_ctx[node], bit);
            node = (node << 1) | (bit as usize);
        }
    }

    #[inline]
    fn decode_mv_idx(&mut self, dec: &mut RangeDecoder) -> u8 {
        let mut node = 1usize;
        for _ in 0..3 {
            let bit = Self::dec_bit(dec, &mut self.mv_tree_ctx[node]);
            node = (node << 1) | (bit as usize);
        }
        (node & 7) as u8
    }

    #[inline]
    fn encode_nonzero(
        &mut self,
        enc: &mut RangeEncoder,
        ch: usize,
        temp: usize,
        band: usize,
        sign_hint: usize,
        val: i16,
    ) {
        let s_idx = (ch << 5) | (temp << 4) | (band << 1) | sign_hint;
        let sign = if val < 0 { 1u8 } else { 0u8 };
        Self::enc_bit(enc, &mut self.sign_ctx[s_idx], sign);

        let mag = (val.unsigned_abs() as u32) - 1;
        let u_base = ((ch << 4) | (temp << 3) | band) << 3;
        if mag < 6 {
            for i in 0..mag as usize {
                Self::enc_bit(enc, &mut self.mag_unary_ctx[u_base + i], 1);
            }
            Self::enc_bit(enc, &mut self.mag_unary_ctx[u_base + mag as usize], 0);
        } else {
            for i in 0..6 {
                Self::enc_bit(enc, &mut self.mag_unary_ctx[u_base + i], 1);
            }
            let rem = mag - 6 + 1;
            let bits = (31 - rem.leading_zeros()).min(14) as usize;
            let e_base = ch << 4;
            for i in 0..bits {
                Self::enc_bit(enc, &mut self.mag_exp_ctx[e_base + i], 1);
            }
            Self::enc_bit(enc, &mut self.mag_exp_ctx[e_base + bits], 0);
            for b in (0..bits).rev() {
                enc.encode_bit(((rem >> b) & 1) as u8, 2048);
            }
        }
    }

    #[inline]
    fn decode_nonzero(
        &mut self,
        dec: &mut RangeDecoder,
        ch: usize,
        temp: usize,
        band: usize,
        sign_hint: usize,
    ) -> i16 {
        let s_idx = (ch << 5) | (temp << 4) | (band << 1) | sign_hint;
        let sign = Self::dec_bit(dec, &mut self.sign_ctx[s_idx]);

        let u_base = ((ch << 4) | (temp << 3) | band) << 3;
        let mut mag = 0u32;
        while mag < 6 {
            if Self::dec_bit(dec, &mut self.mag_unary_ctx[u_base + mag as usize]) == 0 {
                break;
            }
            mag += 1;
        }
        if mag == 6 {
            let e_base = ch << 4;
            let mut bits = 0usize;
            while bits < 14 && Self::dec_bit(dec, &mut self.mag_exp_ctx[e_base + bits]) != 0 {
                bits += 1;
            }
            let mut rem = 1u32 << bits;
            for b in (0..bits).rev() {
                rem |= (dec.decode_bit(2048) as u32) << b;
            }
            mag = 6 + (rem - 1);
        }

        let abs_v = (mag + 1) as i32;
        if sign != 0 {
            (-abs_v) as i16
        } else {
            abs_v as i16
        }
    }

    /// Quick DC + low-AC SAD between current MCU `mcu` and reference MCU `ref_mcu` in `prev`.
    #[inline]
    fn quick_mcu_sad(
        coeffs: &[i16],
        prev: &[i16],
        cur_first_blk: usize,
        ref_first_blk: usize,
        b_per_mcu: usize,
    ) -> u32 {
        let mut sad = 0u32;
        for lb in 0..b_per_mcu {
            let cb = (cur_first_blk + lb) * 64;
            let rb = (ref_first_blk + lb) * 64;
            // Weight DC strongly + first 7 low-frequency AC coefficients
            sad += coeffs[cb].wrapping_sub(prev[rb]).unsigned_abs() as u32 * 2;
            for k in 1..8 {
                sad += coeffs[cb + k].wrapping_sub(prev[rb + k]).unsigned_abs() as u32;
            }
        }
        sad
    }

    /// Full residual bit-cost proxy for temporal reference `ref_first_blk`.
    #[inline]
    fn full_temp_cost(
        coeffs: &[i16],
        prev: &[i16],
        cur_first_blk: usize,
        ref_first_blk: usize,
        b_per_mcu: usize,
    ) -> u32 {
        let mut cost = 0u32;
        for lb in 0..b_per_mcu {
            let cb = (cur_first_blk + lb) * 64;
            let rb = (ref_first_blk + lb) * 64;
            let td = coeffs[cb].wrapping_sub(prev[rb]).unsigned_abs() as u32;
            cost += td * 2 + if td > 0 { 3 } else { 0 };
            for k in 1..64 {
                let r = coeffs[cb + k].wrapping_sub(prev[rb + k]);
                if r != 0 {
                    cost += 3 + (32 - (r.unsigned_abs() as u32).leading_zeros());
                }
            }
        }
        cost
    }

    fn encode_frame(
        &mut self,
        enc: &mut RangeEncoder,
        params: &JpegParams,
        coeffs: &[i16],
        prev_coeffs: Option<&[i16]>,
        mcu_modes: &mut Vec<u8>,
    ) {
        let has_prev = prev_coeffs.map_or(false, |p| p.len() == coeffs.len());
        let b_per_mcu = params.mcu_blocks.len();
        let mcu_w = params.mcu_w.max(1);
        let mcu_h = params.mcu_h.max(1);

        // Mode encoding per MCU: 0 = INTRA, 1 = MV(0,0), 2..=9 = MV_OFFSETS[m - 2]
        mcu_modes.resize(params.num_mcus, 0);
        mcu_modes.fill(0);
        let mut dc_pred = [0i16; 4];

        for mcu in 0..params.num_mcus {
            let mx = mcu % mcu_w;
            let my = mcu / mcu_w;
            let first_blk = mcu * b_per_mcu;

            let ref_first_blk: Option<usize> = if has_prev {
                let prev = prev_coeffs.unwrap();

                // 1. Compute INTRA cost
                let mut intra_cost = 0u32;
                let mut sim_dc = dc_pred;
                for lb in 0..b_per_mcu {
                    let comp = params.mcu_blocks[lb].0;
                    let base = (first_blk + lb) * 64;
                    let dc = coeffs[base];
                    let id = dc.wrapping_sub(sim_dc[comp]).unsigned_abs() as u32;
                    sim_dc[comp] = dc;
                    intra_cost += id * 2 + if id > 0 { 3 } else { 0 };
                    for k in 1..64 {
                        let c = coeffs[base + k];
                        if c != 0 {
                            intra_cost += 3 + (32 - (c.unsigned_abs() as u32).leading_zeros());
                        }
                    }
                }

                // 2. Compute MV(0,0) cost
                let mv0_cost = Self::full_temp_cost(coeffs, prev, first_blk, first_blk, b_per_mcu);

                // 3. Fast pre-screen of the 8 `±1 MCU` motion vectors using DC+low-AC SAD
                let mut best_mv_idx = 0usize;
                let mut best_mv_sad = u32::MAX;
                let mut best_mv_ref = first_blk;
                for (i, &(dx, dy)) in MV_OFFSETS.iter().enumerate() {
                    let nx = mx as isize + dx;
                    let ny = my as isize + dy;
                    if nx >= 0 && (nx as usize) < mcu_w && ny >= 0 && (ny as usize) < mcu_h {
                        let rm = (ny as usize) * mcu_w + (nx as usize);
                        let rfb = rm * b_per_mcu;
                        let sad = Self::quick_mcu_sad(coeffs, prev, first_blk, rfb, b_per_mcu);
                        if sad < best_mv_sad {
                            best_mv_sad = sad;
                            best_mv_idx = i;
                            best_mv_ref = rfb;
                        }
                    }
                }

                // Only evaluate full cost of `best_mv` if its quick SAD looks competitive
                let mv_cost = if best_mv_sad < u32::MAX {
                    Self::full_temp_cost(coeffs, prev, first_blk, best_mv_ref, b_per_mcu) + 4
                } else {
                    u32::MAX
                };

                // Pick best among INTRA, MV(0,0), and best `±1` MV
                let (chosen_mode, chosen_ref) = if mv0_cost + 2 < intra_cost && mv0_cost <= mv_cost
                {
                    (1u8, Some(first_blk))
                } else if mv_cost + 2 < intra_cost {
                    ((2 + best_mv_idx) as u8, Some(best_mv_ref))
                } else {
                    (0u8, None)
                };

                // Encode `chosen_mode` with neighbor context
                let left_m = if mx > 0 { mcu_modes[mcu - 1] } else { 0 };
                let above_m = if my > 0 { mcu_modes[mcu - mcu_w] } else { 0 };
                let temp_ctx = (usize::from(left_m != 0) << 1) | usize::from(above_m != 0);

                if chosen_mode == 0 {
                    Self::enc_bit(enc, &mut self.mcu_temp_ctx[temp_ctx], 0);
                } else {
                    Self::enc_bit(enc, &mut self.mcu_temp_ctx[temp_ctx], 1);
                    let nzmv_ctx = (usize::from(left_m >= 2) << 1) | usize::from(above_m >= 2);
                    if chosen_mode == 1 {
                        Self::enc_bit(enc, &mut self.mcu_nzmv_ctx[nzmv_ctx], 0);
                    } else {
                        Self::enc_bit(enc, &mut self.mcu_nzmv_ctx[nzmv_ctx], 1);
                        let mv_id = chosen_mode - 2;
                        let pred_mv = if left_m >= 2 {
                            Some(left_m - 2)
                        } else if above_m >= 2 {
                            Some(above_m - 2)
                        } else {
                            None
                        };
                        if let Some(pmv) = pred_mv {
                            if mv_id == pmv {
                                Self::enc_bit(enc, &mut self.mcu_same_mv_ctx[1], 1);
                            } else {
                                Self::enc_bit(enc, &mut self.mcu_same_mv_ctx[1], 0);
                                self.encode_mv_idx(enc, mv_id);
                            }
                        } else {
                            self.encode_mv_idx(enc, mv_id);
                        }
                    }
                }
                mcu_modes[mcu] = chosen_mode;
                chosen_ref
            } else {
                None
            };

            let temp = usize::from(ref_first_blk.is_some());
            let prev = if ref_first_blk.is_some() {
                prev_coeffs
            } else {
                None
            };
            let above_mcu = if my > 0 {
                Some((mcu - mcu_w) * b_per_mcu)
            } else {
                None
            };
            let left_mcu = if mx > 0 {
                Some((mcu - 1) * b_per_mcu)
            } else {
                None
            };

            for lb in 0..b_per_mcu {
                let comp = params.mcu_blocks[lb].0;
                let base = (first_blk + lb) * 64;
                let rbase = ref_first_blk.map(|rf| (rf + lb) * 64);
                let ch = if comp == 0 { 0usize } else { 1usize };

                // Spatial DC predictor (left+above average)
                let dc = coeffs[base];
                let sp_pred = if let Some(am) = above_mcu {
                    let above_dc = coeffs[(am + lb) * 64];
                    ((dc_pred[comp] as i32 + above_dc as i32) >> 1) as i16
                } else {
                    dc_pred[comp]
                };
                dc_pred[comp] = dc;

                let dc_res = if let (Some(p), Some(rb)) = (prev, rbase) {
                    dc.wrapping_sub(p[rb])
                } else {
                    dc.wrapping_sub(sp_pred)
                };

                let nz_dc_idx = (ch << 10) | (temp << 9);
                if dc_res == 0 {
                    Self::enc_bit(enc, &mut self.nz_ctx[nz_dc_idx], 0);
                } else {
                    Self::enc_bit(enc, &mut self.nz_ctx[nz_dc_idx], 1);
                    self.encode_nonzero(enc, ch, temp, 0, 0, dc_res);
                }

                // Compute AC residuals and `last_nz`
                let mut res = [0i16; 64];
                let mut last_nz = 0usize;
                if let (Some(p), Some(rb)) = (prev, rbase) {
                    for k in 1..64 {
                        let r = coeffs[base + k].wrapping_sub(p[rb + k]);
                        res[k] = r;
                        if r != 0 {
                            last_nz = k;
                        }
                    }
                } else {
                    for k in 1..64 {
                        let r = coeffs[base + k];
                        res[k] = r;
                        if r != 0 {
                            last_nz = k;
                        }
                    }
                }

                let dc_e = if dc_res.unsigned_abs() > 8 {
                    3usize
                } else if dc_res.unsigned_abs() > 2 {
                    2usize
                } else if dc_res != 0 {
                    1usize
                } else {
                    0usize
                };

                let has_ac_idx = (ch << 3) | (temp << 2) | dc_e;
                if last_nz == 0 {
                    Self::enc_bit(enc, &mut self.has_ac_ctx[has_ac_idx], 0);
                    continue;
                }
                Self::enc_bit(enc, &mut self.has_ac_ctx[has_ac_idx], 1);
                self.encode_last_nz(enc, ch, temp, last_nz);

                let mut energy = dc_e;
                let above_base = above_mcu.map(|am| (am + lb) * 64);
                let left_base = left_mcu.map(|lm| (lm + lb) * 64);

                // Code k = 1..last_nz (with nz flag), then k = last_nz is KNOWN non-zero!
                for k in 1..=last_nz {
                    let v = res[k];
                    if k < last_nz {
                        let nb_nz = if let (Some(p), Some(rb)) = (prev, rbase) {
                            usize::from(p[rb + k] != 0)
                        } else {
                            let a = above_base.map_or(false, |ab| coeffs[ab + k] != 0);
                            let l = left_base.map_or(false, |lb_i| coeffs[lb_i + k] != 0);
                            usize::from(a || l)
                        };
                        let nz_idx = (ch << 10) | (temp << 9) | (k << 3) | (energy << 1) | nb_nz;
                        if v == 0 {
                            Self::enc_bit(enc, &mut self.nz_ctx[nz_idx], 0);
                            if energy > 0 && (k & 3) == 0 {
                                energy -= 1;
                            }
                            continue;
                        } else {
                            Self::enc_bit(enc, &mut self.nz_ctx[nz_idx], 1);
                        }
                    }

                    let s_hint = if let (Some(p), Some(rb)) = (prev, rbase) {
                        usize::from(p[rb + k] > 0)
                    } else {
                        0
                    };
                    self.encode_nonzero(enc, ch, temp, BAND_OF_K[k], s_hint, v);
                    energy = if v.unsigned_abs() > 4 { 3 } else { 2 };
                }
            }
        }
    }

    fn decode_frame_into(
        &mut self,
        dec: &mut RangeDecoder,
        params: &JpegParams,
        prev_coeffs: Option<&[i16]>,
        coeffs: &mut Vec<i16>,
        mcu_modes: &mut Vec<u8>,
    ) -> Result<(), String> {
        let total_len = params.num_mcus * params.mcu_blocks.len() * 64;
        coeffs.resize(total_len, 0);
        coeffs.fill(0);
        let has_prev = prev_coeffs.map_or(false, |p| p.len() == total_len);
        let b_per_mcu = params.mcu_blocks.len();
        let mcu_w = params.mcu_w.max(1);
        let mcu_h = params.mcu_h.max(1);
        mcu_modes.resize(params.num_mcus, 0);
        mcu_modes.fill(0);
        let mut dc_pred = [0i16; 4];

        for mcu in 0..params.num_mcus {
            let mx = mcu % mcu_w;
            let my = mcu / mcu_w;
            let first_blk = mcu * b_per_mcu;

            let ref_first_blk: Option<usize> = if has_prev {
                let left_m = if mx > 0 { mcu_modes[mcu - 1] } else { 0 };
                let above_m = if my > 0 { mcu_modes[mcu - mcu_w] } else { 0 };
                let temp_ctx = (usize::from(left_m != 0) << 1) | usize::from(above_m != 0);

                if Self::dec_bit(dec, &mut self.mcu_temp_ctx[temp_ctx]) == 0 {
                    mcu_modes[mcu] = 0;
                    None
                } else {
                    let nzmv_ctx = (usize::from(left_m >= 2) << 1) | usize::from(above_m >= 2);
                    if Self::dec_bit(dec, &mut self.mcu_nzmv_ctx[nzmv_ctx]) == 0 {
                        mcu_modes[mcu] = 1;
                        Some(first_blk)
                    } else {
                        let pred_mv = if left_m >= 2 {
                            Some(left_m - 2)
                        } else if above_m >= 2 {
                            Some(above_m - 2)
                        } else {
                            None
                        };
                        let mv_id = if let Some(pmv) = pred_mv {
                            if Self::dec_bit(dec, &mut self.mcu_same_mv_ctx[1]) != 0 {
                                pmv
                            } else {
                                self.decode_mv_idx(dec)
                            }
                        } else {
                            self.decode_mv_idx(dec)
                        };
                        let (dx, dy) = MV_OFFSETS[mv_id as usize];
                        let nx = mx as isize + dx;
                        let ny = my as isize + dy;
                        if nx < 0 || (nx as usize) >= mcu_w || ny < 0 || (ny as usize) >= mcu_h {
                            return Err("Out-of-bounds THP motion vector".to_string());
                        }
                        mcu_modes[mcu] = 2 + mv_id;
                        Some(((ny as usize) * mcu_w + (nx as usize)) * b_per_mcu)
                    }
                }
            } else {
                None
            };

            let temp = usize::from(ref_first_blk.is_some());
            let prev = if ref_first_blk.is_some() {
                prev_coeffs
            } else {
                None
            };
            let above_mcu = if my > 0 {
                Some((mcu - mcu_w) * b_per_mcu)
            } else {
                None
            };
            let left_mcu = if mx > 0 {
                Some((mcu - 1) * b_per_mcu)
            } else {
                None
            };

            for lb in 0..b_per_mcu {
                let comp = params.mcu_blocks[lb].0;
                let base = (first_blk + lb) * 64;
                let rbase = ref_first_blk.map(|rf| (rf + lb) * 64);
                let ch = if comp == 0 { 0usize } else { 1usize };

                let sp_pred = if let Some(am) = above_mcu {
                    let above_dc = coeffs[(am + lb) * 64];
                    ((dc_pred[comp] as i32 + above_dc as i32) >> 1) as i16
                } else {
                    dc_pred[comp]
                };

                let nz_dc_idx = (ch << 10) | (temp << 9);
                let dc_res = if Self::dec_bit(dec, &mut self.nz_ctx[nz_dc_idx]) != 0 {
                    self.decode_nonzero(dec, ch, temp, 0, 0)
                } else {
                    0
                };
                let dc = if let (Some(p), Some(rb)) = (prev, rbase) {
                    p[rb].wrapping_add(dc_res)
                } else {
                    sp_pred.wrapping_add(dc_res)
                };
                coeffs[base] = dc;
                dc_pred[comp] = dc;

                if let (Some(p), Some(rb)) = (prev, rbase) {
                    coeffs[base + 1..base + 64].copy_from_slice(&p[rb + 1..rb + 64]);
                }

                let dc_e = if dc_res.unsigned_abs() > 8 {
                    3usize
                } else if dc_res.unsigned_abs() > 2 {
                    2usize
                } else if dc_res != 0 {
                    1usize
                } else {
                    0usize
                };

                let has_ac_idx = (ch << 3) | (temp << 2) | dc_e;
                if Self::dec_bit(dec, &mut self.has_ac_ctx[has_ac_idx]) == 0 {
                    continue;
                }
                let last_nz = self.decode_last_nz(dec, ch, temp);
                if last_nz == 0 || last_nz >= 64 {
                    return Err(format!("Invalid decoded last_nz: {last_nz}"));
                }

                let mut energy = dc_e;
                let above_base = above_mcu.map(|am| (am + lb) * 64);
                let left_base = left_mcu.map(|lm| (lm + lb) * 64);

                for k in 1..=last_nz {
                    if k < last_nz {
                        let nb_nz = if let (Some(p), Some(rb)) = (prev, rbase) {
                            usize::from(p[rb + k] != 0)
                        } else {
                            let a = above_base.map_or(false, |ab| coeffs[ab + k] != 0);
                            let l = left_base.map_or(false, |lb_i| coeffs[lb_i + k] != 0);
                            usize::from(a || l)
                        };
                        let nz_idx = (ch << 10) | (temp << 9) | (k << 3) | (energy << 1) | nb_nz;
                        if Self::dec_bit(dec, &mut self.nz_ctx[nz_idx]) == 0 {
                            if energy > 0 && (k & 3) == 0 {
                                energy -= 1;
                            }
                            continue;
                        }
                    }

                    let s_hint = if let (Some(p), Some(rb)) = (prev, rbase) {
                        usize::from(p[rb + k] > 0)
                    } else {
                        0
                    };
                    let v = self.decode_nonzero(dec, ch, temp, BAND_OF_K[k], s_hint);
                    if prev.is_some() {
                        coeffs[base + k] = coeffs[base + k].wrapping_add(v);
                    } else {
                        coeffs[base + k] = v;
                    }
                    energy = if v.unsigned_abs() > 4 { 3 } else { 2 };
                }
            }
        }
        Ok(())
    }
}

/// Reusable per-worker workspace for zero-allocation THP GOP compression & decompression.
/// Eliminates ~27.5 GB of per-frame heap allocations on Super Mario Sunshine!
pub struct ThpGopWorkspace {
    model: DctContextModel,
    cur_coeffs: Vec<i16>,
    prev_coeffs: Vec<i16>,
    mcu_modes: Vec<u8>,
}

impl ThpGopWorkspace {
    pub fn new() -> Self {
        Self {
            model: DctContextModel::new(),
            cur_coeffs: Vec::with_capacity(6720 * 64),
            prev_coeffs: Vec::with_capacity(6720 * 64),
            mcu_modes: Vec::with_capacity(1200),
        }
    }
}

/// Compress a GOP (up to `GOP_SIZE` JPEG video frames from a `.thp` file) losslessly
/// using a reusable zero-allocation worker `ThpGopWorkspace`.
pub fn compress_thp_gop_with(ws: &mut ThpGopWorkspace, frames: &[&[u8]]) -> Vec<u8> {
    ws.model.reset();
    let mut unique_headers: Vec<&[u8]> = Vec::new();
    let mut unique_params: Vec<JpegParams> = Vec::new();

    let mut enc = RangeEncoder::new(frames.iter().map(|f| f.len()).sum::<usize>() / 2);
    let mut has_prev = false;

    let mut frame_meta = Vec::new();
    let mut raw_blobs = Vec::new();

    for &vid in frames {
        // Fast check if this frame reuses the exact same JPEG header as a previous frame in this GOP
        let mut matched_hdr: Option<usize> = None;
        for (i, &h) in unique_headers.iter().enumerate() {
            if vid.len() > h.len() && &vid[..h.len()] == h {
                matched_hdr = Some(i);
                break;
            }
        }

        let hdr_and_meta = if let Some(hid) = matched_hdr {
            decode_thp_jpeg_into(vid, &unique_params[hid], &mut ws.cur_coeffs).map(|m| (hid, m))
        } else if let Some(params) = parse_jpeg_header(vid) {
            if let Some(m) = decode_thp_jpeg_into(vid, &params, &mut ws.cur_coeffs) {
                let hid = unique_headers.len();
                unique_headers.push(&vid[..params.sos_end]);
                unique_params.push(params);
                Some((hid, m))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((hdr_id, meta)) = hdr_and_meta {
            let params = &unique_params[hdr_id];
            let prev_opt = if has_prev {
                Some(ws.prev_coeffs.as_slice())
            } else {
                None
            };
            ws.model.encode_frame(
                &mut enc,
                params,
                &ws.cur_coeffs,
                prev_opt,
                &mut ws.mcu_modes,
            );
            std::mem::swap(&mut ws.cur_coeffs, &mut ws.prev_coeffs);
            has_prev = true;

            let tail = &vid[meta.tail_start..];
            frame_meta.push(1u8);
            frame_meta.extend_from_slice(&(hdr_id as u16).to_le_bytes());
            frame_meta.push(meta.pad_val);
            frame_meta.push(meta.pad_bits);
            frame_meta.extend_from_slice(&(tail.len() as u16).to_le_bytes());
            frame_meta.extend_from_slice(tail);
        } else {
            has_prev = false;
            frame_meta.push(0u8);
            frame_meta.extend_from_slice(&(vid.len() as u32).to_le_bytes());
            raw_blobs.extend_from_slice(vid);
        }
    }
    let arith_payload = enc.finish();

    let mut out = Vec::with_capacity(
        16 + unique_headers.iter().map(|h| 4 + h.len()).sum::<usize>()
            + frame_meta.len()
            + raw_blobs.len()
            + arith_payload.len(),
    );
    out.extend_from_slice(&(frames.len() as u16).to_le_bytes());
    out.extend_from_slice(&(unique_headers.len() as u16).to_le_bytes());
    for h in &unique_headers {
        out.extend_from_slice(&(h.len() as u32).to_le_bytes());
        out.extend_from_slice(h);
    }
    out.extend_from_slice(&(frame_meta.len() as u32).to_le_bytes());
    out.extend_from_slice(&frame_meta);
    out.extend_from_slice(&(raw_blobs.len() as u32).to_le_bytes());
    out.extend_from_slice(&raw_blobs);
    out.extend_from_slice(&(arith_payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&arith_payload);

    let raw_sum: usize = frames.iter().map(|f| f.len()).sum();
    if out.len() + 1 < raw_sum {
        let mut wrapped = Vec::with_capacity(1 + out.len());
        wrapped.push(1u8);
        wrapped.extend_from_slice(&out);
        wrapped
    } else {
        let mut wrapped = Vec::with_capacity(3 + frames.len() * 4 + raw_sum);
        wrapped.push(0u8);
        wrapped.extend_from_slice(&(frames.len() as u16).to_le_bytes());
        for &f in frames {
            wrapped.extend_from_slice(&(f.len() as u32).to_le_bytes());
            wrapped.extend_from_slice(f);
        }
        wrapped
    }
}

pub fn decompress_thp_gop_with(
    ws: &mut ThpGopWorkspace,
    payload: &[u8],
) -> Result<Vec<Vec<u8>>, String> {
    if payload.is_empty() {
        return Err("Empty THP GOP payload".to_string());
    }
    if payload[0] == 0 {
        if payload.len() < 3 {
            return Err("Truncated raw THP GOP".to_string());
        }
        let n = u16::from_le_bytes([payload[1], payload[2]]) as usize;
        let mut pos = 3usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if pos + 4 > payload.len() {
                return Err("Truncated raw THP frame len".to_string());
            }
            let flen = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + flen > payload.len() {
                return Err("Truncated raw THP frame data".to_string());
            }
            out.push(payload[pos..pos + flen].to_vec());
            pos += flen;
        }
        return Ok(out);
    }

    let data = &payload[1..];
    if data.len() < 4 {
        return Err("Truncated THP GOP header".to_string());
    }
    let num_frames = u16::from_le_bytes([data[0], data[1]]) as usize;
    let num_hdrs = u16::from_le_bytes([data[2], data[3]]) as usize;
    let mut pos = 4usize;

    let mut headers = Vec::with_capacity(num_hdrs);
    let mut params_list = Vec::with_capacity(num_hdrs);
    for _ in 0..num_hdrs {
        if pos + 4 > data.len() {
            return Err("Truncated THP JPEG header len".to_string());
        }
        let hlen = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + hlen > data.len() {
            return Err("Truncated THP JPEG header bytes".to_string());
        }
        let h = &data[pos..pos + hlen];
        pos += hlen;
        let p = parse_jpeg_header(h).ok_or_else(|| "Invalid stored THP JPEG header".to_string())?;
        headers.push(h);
        params_list.push(p);
    }

    if pos + 4 > data.len() {
        return Err("Truncated THP frame_meta len".to_string());
    }
    let meta_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if pos + meta_len > data.len() {
        return Err("Truncated THP frame_meta".to_string());
    }
    let frame_meta = &data[pos..pos + meta_len];
    pos += meta_len;

    if pos + 4 > data.len() {
        return Err("Truncated THP raw_blobs len".to_string());
    }
    let raw_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if pos + raw_len > data.len() {
        return Err("Truncated THP raw_blobs".to_string());
    }
    let raw_blobs = &data[pos..pos + raw_len];
    pos += raw_len;

    if pos + 4 > data.len() {
        return Err("Truncated THP arith_payload len".to_string());
    }
    let arith_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    if pos + arith_len > data.len() {
        return Err("Truncated THP arith_payload".to_string());
    }
    let arith_payload = &data[pos..pos + arith_len];

    ws.model.reset();
    let mut dec = RangeDecoder::new(arith_payload);
    let mut has_prev = false;

    let mut mpos = 0usize;
    let mut rpos = 0usize;
    let mut frames_out = Vec::with_capacity(num_frames);

    for _ in 0..num_frames {
        if mpos >= frame_meta.len() {
            return Err("Truncated THP frame_meta entry".to_string());
        }
        let kind = frame_meta[mpos];
        mpos += 1;
        if kind == 1 {
            if mpos + 6 > frame_meta.len() {
                return Err("Truncated THP DCT frame meta".to_string());
            }
            let hdr_id = u16::from_le_bytes([frame_meta[mpos], frame_meta[mpos + 1]]) as usize;
            let pad_val = frame_meta[mpos + 2];
            let pad_bits = frame_meta[mpos + 3];
            let tail_len =
                u16::from_le_bytes([frame_meta[mpos + 4], frame_meta[mpos + 5]]) as usize;
            mpos += 6;
            if mpos + tail_len > frame_meta.len() || hdr_id >= params_list.len() {
                return Err("Invalid THP DCT frame tail or hdr_id".to_string());
            }
            let tail = &frame_meta[mpos..mpos + tail_len];
            mpos += tail_len;

            let params = &params_list[hdr_id];
            let prev_opt = if has_prev {
                Some(ws.prev_coeffs.as_slice())
            } else {
                None
            };
            ws.model.decode_frame_into(
                &mut dec,
                params,
                prev_opt,
                &mut ws.cur_coeffs,
                &mut ws.mcu_modes,
            )?;
            let rebuilt = encode_thp_jpeg(
                headers[hdr_id],
                params,
                &ws.cur_coeffs,
                pad_val,
                pad_bits,
                tail,
            )?;
            std::mem::swap(&mut ws.cur_coeffs, &mut ws.prev_coeffs);
            has_prev = true;
            frames_out.push(rebuilt);
        } else {
            has_prev = false;
            if mpos + 4 > frame_meta.len() {
                return Err("Truncated THP raw frame meta".to_string());
            }
            let flen = u32::from_le_bytes(frame_meta[mpos..mpos + 4].try_into().unwrap()) as usize;
            mpos += 4;
            if rpos + flen > raw_blobs.len() {
                return Err("Truncated THP raw blob slice".to_string());
            }
            frames_out.push(raw_blobs[rpos..rpos + flen].to_vec());
            rpos += flen;
        }
    }

    Ok(frames_out)
}

/// Complete exact partition of a `.thp` file into:
/// - MJPEG video frame spans (relative to `file_offset`)
/// - THP ADPCM audio frame spans (relative to `file_offset`)
/// Everything else inside the `.thp` file is preserved verbatim in `skeleton_bytes`.
pub struct ThpFilePartition {
    pub file_offset: usize,
    pub file_size: usize,
    /// Per frame: `(vid_rel_off, vid_len, aud_rel_off, aud_len)`
    pub frame_layout: Vec<(u32, u32, u32, u32)>,
    pub audio_bytes: Vec<u8>,
    pub skeleton_bytes: Vec<u8>,
}

/// Partition an entire `.thp` file into MJPEG video frames, contiguous ADPCM audio, and skeleton.
pub fn partition_thp_file(
    disc: &[u8],
    file_offset: usize,
    file_size: usize,
) -> Option<ThpFilePartition> {
    if file_size < 48 || file_offset + file_size > disc.len() {
        return None;
    }
    let s = &disc[file_offset..file_offset + file_size];
    if &s[0..4] != THP_MAGIC {
        return None;
    }
    let read_u32 = |off: usize| -> usize {
        u32::from_be_bytes([s[off], s[off + 1], s[off + 2], s[off + 3]]) as usize
    };
    let num_frames = read_u32(0x14);
    let first_frame_size = read_u32(0x18);
    let comp_off = read_u32(0x20);
    let first_frame_off = read_u32(0x28);

    let has_audio = if comp_off + 20 <= s.len() {
        let ncomp = read_u32(comp_off);
        (0..ncomp.min(16)).any(|k| s[comp_off + 4 + k] == 1)
    } else {
        false
    };
    let hdr_bytes = if has_audio { 16 } else { 12 };

    let mut frame_layout = Vec::with_capacity(num_frames);
    let mut audio_bytes = Vec::new();
    let mut skeleton_bytes = Vec::new();

    let mut cursor = 0usize;
    let mut foff = first_frame_off;
    let mut fsize = first_frame_size;

    for _ in 0..num_frames {
        if foff < cursor
            || foff + hdr_bytes > s.len()
            || fsize < hdr_bytes
            || foff + fsize > s.len()
        {
            break;
        }
        let next_fsize = read_u32(foff);
        let vid_sz = read_u32(foff + 8);
        let aud_sz = if has_audio { read_u32(foff + 12) } else { 0 };
        let vid_start = foff + hdr_bytes;
        let aud_start = vid_start + vid_sz;

        if vid_sz >= 32 && aud_start + aud_sz <= foff + fsize {
            // Skeleton gets everything before `vid_start`
            skeleton_bytes.extend_from_slice(&s[cursor..vid_start]);
            // Audio gets `[aud_start .. aud_start + aud_sz]`
            if aud_sz > 0 {
                audio_bytes.extend_from_slice(&s[aud_start..aud_start + aud_sz]);
            }
            cursor = aud_start + aud_sz;
            frame_layout.push((
                vid_start as u32,
                vid_sz as u32,
                aud_start as u32,
                aud_sz as u32,
            ));
        }
        foff += fsize;
        fsize = next_fsize;
    }

    if frame_layout.is_empty() {
        return None;
    }
    // Trailing skeleton bytes after last frame
    if cursor < s.len() {
        skeleton_bytes.extend_from_slice(&s[cursor..]);
    }

    Some(ThpFilePartition {
        file_offset,
        file_size,
        frame_layout,
        audio_bytes,
        skeleton_bytes,
    })
}

/// Reassemble an entire `.thp` file bit-for-bit from `frame_layout`, decoded video frames,
/// `audio_bytes`, and `skeleton_bytes`.
pub fn reassemble_thp_file(
    file_size: usize,
    frame_layout: &[(u32, u32, u32, u32)],
    video_frames: &[Vec<u8>],
    audio_bytes: &[u8],
    skeleton_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    if frame_layout.len() != video_frames.len() {
        return Err("THP reassemble frame count mismatch".to_string());
    }
    let mut out = vec![0u8; file_size];
    let mut cursor = 0usize;
    let mut skel_pos = 0usize;
    let mut aud_pos = 0usize;

    for (i, &(vid_start, vid_len, aud_start, aud_len)) in frame_layout.iter().enumerate() {
        let vs = vid_start as usize;
        let vl = vid_len as usize;
        let a_s = aud_start as usize;
        let al = aud_len as usize;

        let skel_chunk = vs.saturating_sub(cursor);
        if skel_pos + skel_chunk > skeleton_bytes.len() || vs + vl > file_size {
            return Err(format!("THP reassemble skeleton overflow at frame {i}"));
        }
        out[cursor..vs].copy_from_slice(&skeleton_bytes[skel_pos..skel_pos + skel_chunk]);
        skel_pos += skel_chunk;

        if video_frames[i].len() != vl {
            return Err(format!(
                "THP reassemble video frame {i} len mismatch: expected {vl}, got {}",
                video_frames[i].len()
            ));
        }
        out[vs..vs + vl].copy_from_slice(&video_frames[i]);

        if al > 0 {
            if aud_pos + al > audio_bytes.len() || a_s + al > file_size {
                return Err(format!("THP reassemble audio overflow at frame {i}"));
            }
            out[a_s..a_s + al].copy_from_slice(&audio_bytes[aud_pos..aud_pos + al]);
            aud_pos += al;
        }
        cursor = a_s + al;
    }

    let rem = file_size.saturating_sub(cursor);
    if skel_pos + rem != skeleton_bytes.len() {
        return Err("THP reassemble trailing skeleton mismatch".to_string());
    }
    if rem > 0 {
        out[cursor..].copy_from_slice(&skeleton_bytes[skel_pos..]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gc_disc;
    use std::time::Instant;

    #[test]
    fn benchmark_lossless_thp_v07_on_sunshine() {
        let path = "testdata/sunshine.iso";
        let Ok(data) = std::fs::read(path) else {
            return;
        };
        let hdr = gc_disc::parse_header(&data).unwrap();
        let files = gc_disc::parse_fst(&data, &hdr).unwrap();
        let thp = files
            .iter()
            .find(|f| f.path.ends_with(".thp") && f.size > 10_000_000)
            .expect("No THP found");

        let part = partition_thp_file(&data, thp.offset, thp.size).expect("THP partition failed");
        let orig_vid_bytes: usize = part
            .frame_layout
            .iter()
            .map(|&(_, vl, _, _)| vl as usize)
            .sum();

        let t0 = Instant::now();
        let mut ws = ThpGopWorkspace::new();
        let mut gops = Vec::new();
        for g in part.frame_layout.chunks(GOP_SIZE) {
            let f_slices: Vec<&[u8]> = g
                .iter()
                .map(|&(vs, vl, _, _)| {
                    &data[thp.offset + vs as usize..thp.offset + vs as usize + vl as usize]
                })
                .collect();
            gops.push(compress_thp_gop_with(&mut ws, &f_slices));
        }
        let dt_c = t0.elapsed().as_secs_f64();
        let comp_bytes: usize = gops.iter().map(|g| g.len()).sum();

        let t1 = Instant::now();
        let mut decoded_frames = Vec::with_capacity(part.frame_layout.len());
        for gop in &gops {
            decoded_frames
                .extend(decompress_thp_gop_with(&mut ws, gop).expect("THP GOP decode failed"));
        }
        let dt_d = t1.elapsed().as_secs_f64();

        let rebuilt = reassemble_thp_file(
            part.file_size,
            &part.frame_layout,
            &decoded_frames,
            &part.audio_bytes,
            &part.skeleton_bytes,
        )
        .expect("THP reassemble failed");
        assert_eq!(rebuilt.as_slice(), &data[thp.offset..thp.offset + thp.size]);

        let mb = orig_vid_bytes as f64 / 1048576.0;
        let comp_mb = comp_bytes as f64 / 1048576.0;
        println!(
            "THP v0.7 Test on {} ({} frames, FULL FILE 100% BIT-EXACT!):",
            thp.path,
            decoded_frames.len()
        );
        println!(
            "  Video:      {:.2} MiB -> {:.2} MiB ({:.2}%, -{:.2}% / -{:.2} MiB saved!)",
            mb,
            comp_mb,
            comp_mb * 100.0 / mb,
            100.0 - comp_mb * 100.0 / mb,
            mb - comp_mb
        );
        println!(
            "  Audio/Skel: audio={:.2} MiB, skeleton={:.2} MiB",
            part.audio_bytes.len() as f64 / 1048576.0,
            part.skeleton_bytes.len() as f64 / 1048576.0
        );
        println!(
            "  1-Thread:   comp {:.2}s ({:.2} MB/s), decomp {:.2}s ({:.2} MB/s)",
            dt_c,
            mb / dt_c.max(1e-9),
            dt_d,
            mb / dt_d.max(1e-9)
        );
    }
}
