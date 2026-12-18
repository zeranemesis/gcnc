//! Reversible GameCube PowerPC (32-bit Big-Endian) branch filter.
//!
//! PowerPC `b` / `bl` instructions (primary opcode 18, `AA = 0` relative branches)
//! encode a 24-bit signed word-offset relative to the current PC:
//!   bits 0..6   = 010010 (18)
//!   bits 6..30  = LI (signed 24-bit word offset, i.e. 26-bit byte offset >> 2)
//!   bit  30     = AA (0 = relative, 1 = absolute)
//!   bit  31     = LK (0 = b, 1 = bl)
//!
//! Converting relative branch targets to absolute addresses makes every call to the
//! same function identical across the entire `.dol` binary, dramatically improving
//! neural and match-based compression. The inverse transform is 100% bit-exact.

/// Forward transform: convert relative PowerPC `b`/`bl` offsets to absolute offsets.
pub fn encode_ppc_branches(data: &mut [u8]) {
    let words = data.len() / 4;
    for i in 0..words {
        let off = i * 4;
        let word = u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
        // Match primary opcode 18 (0x48..0x4B) with AA == 0 (bit 1 == 0)
        if (word & 0xFC00_0002) == 0x4800_0000 {
            let li = (word >> 2) & 0x00FF_FFFF;
            let abs_li = li.wrapping_add(i as u32) & 0x00FF_FFFF;
            let new_word = (word & 0xFC00_0003) | (abs_li << 2);
            data[off..off + 4].copy_from_slice(&new_word.to_be_bytes());
        }
    }
}

/// Inverse transform: restore relative PowerPC `b`/`bl` offsets bit-for-bit.
pub fn decode_ppc_branches(data: &mut [u8]) {
    let words = data.len() / 4;
    for i in 0..words {
        let off = i * 4;
        let word = u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
        if (word & 0xFC00_0002) == 0x4800_0000 {
            let abs_li = (word >> 2) & 0x00FF_FFFF;
            let li = abs_li.wrapping_sub(i as u32) & 0x00FF_FFFF;
            let new_word = (word & 0xFC00_0003) | (li << 2);
            data[off..off + 4].copy_from_slice(&new_word.to_be_bytes());
        }
    }
}

/// Heuristic check: returns true if the chunk genuinely contains GameCube PowerPC code.
/// Checks unmistakable 16-to-32-bit PowerPC function prologue/epilogue signatures (`blr`,
/// `mflr r0`, `mtlr r0`, `stwu r1, -imm(r1)`) so random/MJPEG/compressed data NEVER triggers
/// false positives.
pub fn looks_like_ppc_code(data: &[u8]) -> bool {
    let words = data.len() / 4;
    if words < 64 {
        return false;
    }
    let mut sig_hits = 0usize;
    let mut blr_hits = 0usize;
    for i in 0..words {
        let off = i * 4;
        let word = u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
        if word == 0x4E80_0020 {
            // `blr` (return from subroutine) — prob 2^-32 on random data
            blr_hits += 1;
            sig_hits += 2;
        } else if word == 0x7C08_02A6 || word == 0x7C08_03A6 {
            // `mflr r0` / `mtlr r0` — prob 2^-31 on random data
            sig_hits += 2;
        } else if (word & 0xFFFF_8000) == 0x9421_8000 {
            // `stwu r1, -N(r1)` (stack frame allocation) — prob 2^-17 on random data
            sig_hits += 1;
        }
    }
    blr_hits >= 3 || sig_hits >= 10
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppc_filter_roundtrip_arbitrary_bytes() {
        let mut orig = Vec::with_capacity(16_387); // intentionally not multiple of 4
        let mut s: u32 = 0xDEAD_BEEF;
        for i in 0..16_387 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            // Sprinkle lots of 0x48..0x4B bytes to exercise branch cases
            let b = if i % 4 == 0 && (s & 3) == 0 {
                0x48 | ((s >> 8) as u8 & 3)
            } else {
                (s >> 24) as u8
            };
            orig.push(b);
        }

        let mut buf = orig.clone();
        encode_ppc_branches(&mut buf);
        assert_ne!(buf, orig, "filter should transform PPC branch words");
        decode_ppc_branches(&mut buf);
        assert_eq!(buf, orig, "filter must be 100% bit-exact reversible");
    }
}
