//! From-scratch Nintendo GameCube Lagged Fibonacci Generator (LFG) junk-data codec.
//!
//! GameCube retail discs fill unused space between files with deterministic pseudo-random
//! padding generated in 32 KiB (`0x8000`) blocks by a 521-word XOR Lagged Fibonacci Generator
//! (`w[i] = w[i - 521] ^ w[i - 32]`) initialized from a 17-word (68-byte) seed.
//!
//! Recovering the 68-byte seed lets us compress 32,768 bytes of high-entropy GameCube junk
//! down to 68 bytes (a 481:1 ratio) with 100% bit-exact reconstruction!

pub const LFG_K: usize = 521;
pub const LFG_J: usize = 32;
pub const LFG_SEED_WORDS: usize = 17;
pub const LFG_SEED_BYTES: usize = LFG_SEED_WORDS * 4; // 68 bytes
pub const LFG_BLOCK_SIZE: usize = 0x8000; // 32 KiB

/// One LFG forward step in-place on the 521-word state.
#[inline]
pub fn lfg_forward(buf: &mut [u32; LFG_K]) {
    for i in 0..LFG_J {
        buf[i] ^= buf[i + LFG_K - LFG_J];
    }
    for i in LFG_J..LFG_K {
        buf[i] ^= buf[i - LFG_J];
    }
}

/// Exact inverse of `lfg_forward`.
#[inline]
pub fn lfg_backward(buf: &mut [u32; LFG_K]) {
    for i in (LFG_J..LFG_K).rev() {
        buf[i] ^= buf[i - LFG_J];
    }
    for i in (0..LFG_J).rev() {
        buf[i] ^= buf[i + LFG_K - LFG_J];
    }
}

/// Initialize the 521-word LFG state from 17 big-endian `u32` seed words
/// using the exact Nintendo GameCube SDK formula (including the 2-bit shift quirk + 4 warmups).
pub fn lfg_init_from_seed(seed: &[u32; LFG_SEED_WORDS]) -> [u32; LFG_K] {
    let mut buf = [0u32; LFG_K];
    buf[..LFG_SEED_WORDS].copy_from_slice(seed);

    for i in LFG_SEED_WORDS..LFG_K {
        buf[i] = (buf[i - 17] << 23) ^ (buf[i - 16] >> 9) ^ buf[i - 1];
    }

    // Nintendo's LFG quirk: bits 16..23 are replaced by bits 18..25 (`>> 2`)
    for x in &mut buf {
        *x = (*x & 0xFF00_FFFF) | ((*x >> 2) & 0x00FF_0000);
    }

    for _ in 0..4 {
        lfg_forward(&mut buf);
    }
    buf
}

/// Generate `out.len()` bytes of GameCube LFG junk data from a 17-word seed,
/// starting at `byte_offset` within the 32 KiB block.
pub fn lfg_generate_bytes(seed: &[u32; LFG_SEED_WORDS], byte_offset: usize, out: &mut [u8]) {
    let mut buf = lfg_init_from_seed(seed);
    let mut word_idx = byte_offset / 4;
    let sub_byte = byte_offset % 4;

    let full_rounds = word_idx / LFG_K;
    for _ in 0..full_rounds {
        lfg_forward(&mut buf);
    }
    let mut pos = word_idx % LFG_K;
    let mut out_pos = 0usize;

    if sub_byte != 0 && out_pos < out.len() {
        let bytes = buf[pos].to_be_bytes();
        let take = (4 - sub_byte).min(out.len());
        out[..take].copy_from_slice(&bytes[sub_byte..sub_byte + take]);
        out_pos += take;
        pos += 1;
        if pos == LFG_K {
            lfg_forward(&mut buf);
            pos = 0;
        }
    }

    while out_pos + 4 <= out.len() {
        let bytes = buf[pos].to_be_bytes();
        out[out_pos..out_pos + 4].copy_from_slice(&bytes);
        out_pos += 4;
        pos += 1;
        if pos == LFG_K {
            lfg_forward(&mut buf);
            pos = 0;
        }
    }

    if out_pos < out.len() {
        let bytes = buf[pos].to_be_bytes();
        let rem = out.len() - out_pos;
        out[out_pos..].copy_from_slice(&bytes[..rem]);
    }
    let _ = &mut word_idx;
}

/// Attempt to recover the exact 17-word LFG seed from a 32 KiB-aligned block slice `block`
/// (must be `>= 2084` bytes, typically 32 KiB `0x8000`).
/// Returns `Some(seed)` ONLY if regenerating the ENTIRE `block` matches **bit-for-bit**!
pub fn detect_lfg_block(block: &[u8]) -> Option<[u32; LFG_SEED_WORDS]> {
    if block.len() < LFG_K * 4 || block.len() > LFG_BLOCK_SIZE {
        return None;
    }

    // Quick O(1) rejection check on word 521 before doing any work
    if block.len() >= (LFG_K + 4) * 4 {
        for k in 0..4 {
            let i = LFG_K + k;
            let wi = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
            let w1 = u32::from_be_bytes(
                block[(i - LFG_K) * 4..(i - LFG_K) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            let w2 = u32::from_be_bytes(
                block[(i - LFG_J) * 4..(i - LFG_J) * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            if wi != (w1 ^ w2) {
                return None;
            }
        }
    }

    // Load first 521 big-endian words and invert 4 LFG forward steps
    let mut buf = [0u32; LFG_K];
    for i in 0..LFG_K {
        let off = i * 4;
        buf[i] = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
    }
    for _ in 0..4 {
        lfg_backward(&mut buf);
    }

    // Recover all 32 bits of the 17 seed words directly:
    // - bits 24..31: untouched in buf[i]
    // - bits 18..23: shifted down by 2 into bits 16..21 of buf[i]
    // - bits 16..17: shifted down by 9 into bits 7..8 of (buf[i+16] ^ buf[i+15])
    // - bits  0..15: untouched in buf[i]
    let mut seed = [0u32; LFG_SEED_WORDS];
    for i in 0..LFG_SEED_WORDS {
        let hi = buf[i] & 0xFF00_0000;
        let mid_hi = (buf[i] & 0x003F_0000) << 2;
        let mid_lo = ((buf[i + 16] ^ buf[i + 15]) & 0x0180) << 9;
        let lo = buf[i] & 0x0000_FFFF;
        seed[i] = hi | mid_hi | mid_lo | lo;
    }

    // Verify 100% bit-exact match across the ENTIRE block!
    let mut verify = lfg_init_from_seed(&seed);
    let mut pos = 0usize;
    let mut off = 0usize;
    while off + 4 <= block.len() {
        let expected = verify[pos].to_be_bytes();
        if block[off..off + 4] != expected {
            return None;
        }
        off += 4;
        pos += 1;
        if pos == LFG_K {
            lfg_forward(&mut verify);
            pos = 0;
        }
    }
    if off < block.len() {
        let expected = verify[pos].to_be_bytes();
        let rem = block.len() - off;
        if block[off..] != expected[..rem] {
            return None;
        }
    }

    Some(seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_backward_exact_inverse() {
        let mut buf = [0u32; LFG_K];
        for i in 0..LFG_K {
            buf[i] = (i as u32).wrapping_mul(0x9E37_79B9);
        }
        let orig = buf;
        for _ in 0..4 {
            lfg_forward(&mut buf);
        }
        assert_ne!(buf, orig);
        for _ in 0..4 {
            lfg_backward(&mut buf);
        }
        assert_eq!(buf, orig);
    }

    #[test]
    fn verify_lfg_recovery_on_animal_crossing() {
        let path = "testdata/animal_crossing.iso";
        let Ok(data) = std::fs::read(path) else {
            return;
        };

        // Scan ALL 32 KiB blocks across the entire 1.46 GB ISO!
        let total_blocks = data.len() / LFG_BLOCK_SIZE;
        let mut lfg_blocks = 0usize;
        let mut zero_blocks = 0usize;
        let mut other_blocks = 0usize;

        for b in 0..total_blocks {
            let slice = &data[b * LFG_BLOCK_SIZE..(b + 1) * LFG_BLOCK_SIZE];
            if slice.iter().all(|&x| x == 0) {
                zero_blocks += 1;
            } else if let Some(seed) = detect_lfg_block(slice) {
                lfg_blocks += 1;
                // Spot-check full regeneration on first 5 LFG blocks
                if lfg_blocks <= 5 {
                    let mut regen = vec![0u8; LFG_BLOCK_SIZE];
                    lfg_generate_bytes(&seed, 0, &mut regen);
                    assert_eq!(regen, slice, "LFG regen mismatch at block {b}");
                }
            } else {
                other_blocks += 1;
            }
        }

        println!(
            "Animal Crossing 32 KiB block scan ({total_blocks} blocks = {:.2} MiB):",
            data.len() as f64 / 1048576.0
        );
        println!(
            "  LFG junk blocks (68B seed each!): {} ({:.2} MiB -> {:.2} MiB seeds)",
            lfg_blocks,
            (lfg_blocks * LFG_BLOCK_SIZE) as f64 / 1048576.0,
            (lfg_blocks * LFG_SEED_BYTES) as f64 / 1048576.0
        );
        println!(
            "  Zero blocks:                      {} ({:.2} MiB)",
            zero_blocks,
            (zero_blocks * LFG_BLOCK_SIZE) as f64 / 1048576.0
        );
        println!(
            "  Real game data blocks:            {} ({:.2} MiB)",
            other_blocks,
            (other_blocks * LFG_BLOCK_SIZE) as f64 / 1048576.0
        );
        assert!(
            lfg_blocks > 30_000,
            "Expected >30,000 LFG junk blocks in Animal Crossing"
        );
    }
}
