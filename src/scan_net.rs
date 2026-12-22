//! GCA7 record 14. Neural conditional rANS over JPEG Huffman symbols.
//! The Huffman mapping is a reversible bit transform even for non-JPEG data.
//! Amplitude bits are bypass-coded. The unfinished byte and tail are verbatim.
use crate::scan_symbols::{self as scan, ROWS};
use std::sync::OnceLock;
const FREQ: [&[u8; ROWS * 512]; 3] = [
    include_bytes!("../training/scan1.bin"),
    include_bytes!("../training/scan2.bin"),
    include_bytes!("../training/scan3.bin"),
];
const L: u32 = 1 << 23;
pub fn fingerprint() -> &'static [u8; 32] {
    use sha2::{Digest, Sha256};
    static ID: OnceLock<[u8; 32]> = OnceLock::new();
    ID.get_or_init(|| {
        Sha256::new()
            .chain_update(scan::CODES[0])
            .chain_update(scan::CODES[1])
            .chain_update(FREQ[0])
            .chain_update(FREQ[1])
            .finalize()
            .into()
    })
}
pub fn extended_fingerprint() -> &'static [u8; 32] {
    use sha2::{Digest, Sha256};
    static ID: OnceLock<[u8; 32]> = OnceLock::new();
    ID.get_or_init(|| {
        Sha256::new()
            .chain_update(fingerprint())
            .chain_update(scan::CODES[2])
            .chain_update(FREQ[2])
            .finalize()
            .into()
    })
}
struct Tables {
    enc: Vec<(u32, u32)>,
    dec: Vec<u8>,
}
fn tables(id: usize) -> &'static Tables {
    static T: [OnceLock<Tables>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    T[id].get_or_init(|| {
        let mut enc = vec![(0, 0); ROWS * 256];
        let mut dec = vec![0; ROWS * 4096];
        for row in 0..ROWS {
            let mut start = 0;
            for s in 0..256 {
                let i = row * 256 + s;
                let f = u16::from_le_bytes([FREQ[id][i * 2], FREQ[id][i * 2 + 1]]) as usize;
                assert_eq!(f != 0, scan::code(id, scan::table(row), s as u8).0 != 0);
                enc[i] = (start as u32, f as u32);
                dec[row * 4096 + start..row * 4096 + start + f].fill(s as u8);
                start += f;
            }
            assert_eq!(start, 4096);
        }
        Tables { enc, dec }
    })
}
/// The DHT segment preceding the 14-byte SOS selects the fixed predictor.
/// This is only an encoding hint. GCA7/8 use bit 31. GCA9 reserves bit 30 for the third table.
pub fn select(x: &[u8], start: usize, extended: bool) -> Option<usize> {
    // Some THP streams insert a 19-byte SOF0 between DHT and SOS.
    if extended && start >= 453 && x[start - 33..start - 29] == [255, 192, 0, 17] {
        let j = start - 453;
        if x[j..j + 4] == [255, 196, 1, 162]
            && x[j + 4..j + 22] == [0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        {
            return Some(2);
        }
    }
    for (id, len) in [416usize, 317].into_iter().enumerate() {
        if start >= len + 18 {
            let j = start - len - 18;
            if x[j..j + 2] == [255, 196]
                && u16::from_be_bytes([x[j + 2], x[j + 3]]) as usize == len + 2
            {
                if extended
                    && id == 0
                    && x[j + 4..j + 22] == [0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
                {
                    return Some(2);
                }
                return Some(id);
            }
        }
    }
    None
}
pub fn encode(id: usize, x: &[u8]) -> Option<Vec<u8>> {
    if !(512..=1 << 20).contains(&x.len()) {
        return None;
    }
    let t = tables(id);
    let mut tokens = Vec::with_capacity(x.len() * 2);
    let pos = scan::parse(id, x, |r, s, v| {
        tokens.push(((r as u32) << 20) | ((s as u32) << 12) | v)
    });
    if pos < 2048 {
        return None;
    }
    let mut out = Vec::with_capacity(x.len());
    out.push(14);
    out.extend(((pos as u32) | [0u32, 1 << 31, 1 << 30][id]).to_le_bytes());
    out.extend(&x[pos / 8..]);
    let base = out.len();
    let mut z = L;
    for &token in tokens.iter().rev() {
        let n = (token >> 12) & 15;
        if n != 0 {
            while z >= ((L >> n) << 8) {
                out.push(z as u8);
                z >>= 8;
            }
            z = (z << n) | (token & 4095);
        }
        let (start, f) = t.enc[(token >> 12) as usize];
        while z >= ((L >> 12) << 8) * f {
            out.push(z as u8);
            z >>= 8;
        }
        z = ((z / f) << 12) + z % f + start;
        if out.len() >= x.len() {
            return None;
        }
    }
    out.extend(z.to_be_bytes());
    if out.len() > x.len() {
        return None;
    }
    out[base..].reverse();
    Some(out)
}
pub fn decode(data: &[u8], n: usize) -> Result<Vec<u8>, String> {
    if !(512..=1 << 20).contains(&n) || data.len() < 8 {
        return Err("invalid scan length".into());
    }
    let field = u32::from_le_bytes(data[..4].try_into().unwrap());
    let id = match field >> 30 {
        0 => 0,
        2 => 1,
        1 => 2,
        _ => return Err("invalid scan table".into()),
    };
    let pos = (field & 0x3fff_ffff) as usize;
    if pos < 2048 || pos >= 8 * n {
        return Err("invalid scan boundary".into());
    }
    let base = 4 + n - pos / 8;
    if data.len() < base + 4 {
        return Err("short scan".into());
    }
    let tail = &data[4..base];
    let mut z = u32::from_le_bytes(data[base..base + 4].try_into().unwrap());
    if !(L..L * 256).contains(&z) {
        return Err("invalid scan state".into());
    }
    let mut stream = data[base + 4..].iter();
    let mut out = Vec::with_capacity(n);
    let mut ctx = scan::Context::default();
    let t = tables(id);
    let mut buf = 0u64;
    let mut bits = 0usize;
    while out.len() * 8 + bits < pos {
        let row = ctx.row();
        let slot = z & 4095;
        let s = t.dec[row * 4096 + slot as usize];
        let (start, f) = t.enc[row * 256 + s as usize];
        z = (z >> 12) * f + (slot - start);
        while z < L {
            z = (z << 8) | *stream.next().ok_or("short scan symbol")? as u32
        }
        let size = (s & 15) as u32;
        let v = z & ((1 << size) - 1);
        z >>= size;
        while z < L {
            z = (z << 8) | *stream.next().ok_or("short scan amplitude")? as u32
        }
        let (len, code) = scan::code(id, scan::table(row), s);
        buf = (buf << (len + size)) | ((code << size) | v) as u64;
        bits += (len + size) as usize;
        while bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8)
        }
        ctx.step(s);
    }
    if out.len() * 8 + bits != pos
        || z != L
        || !stream.as_slice().is_empty()
        || (buf & ((1 << bits) - 1)) != ((tail[0] as u64) >> (8 - bits))
    {
        return Err("invalid scan termination".into());
    }
    out.extend_from_slice(tail);
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_header_between_tables_and_scan() {
        let mut x = [0; 453];
        x[..14].copy_from_slice(&[255, 196, 1, 162, 0, 0, 1, 5, 1, 1, 1, 1, 1, 1]);
        x[420..424].copy_from_slice(&[255, 192, 0, 17]);
        assert_eq!(select(&x, 453, true), Some(2));
        assert_eq!(select(&x, 453, false), None);
        x[423] = 16;
        assert_eq!(select(&x, 453, true), None);
    }
    #[test]
    fn golden_and_corruption() {
        for id in 0..3 {
            let mut x = Vec::new();
            let mut buf = 0u32;
            let mut bits = 0;
            for _ in 0..2048 {
                for table in [0, 2, 0, 2, 0, 2, 0, 2, 1, 3, 1, 3] {
                    let (n, c) = scan::code(id, table, 0);
                    buf = (buf << n) | c;
                    bits += n;
                    while bits >= 8 {
                        bits -= 8;
                        x.push((buf >> bits) as u8);
                    }
                }
            }
            assert_eq!(bits, 0);
            let y = encode(id, &x).unwrap();
            assert_eq!(decode(&y[1..], x.len()).unwrap(), x);
            for n in [0, 5, 12, y.len() - 2] {
                assert!(decode(&y[1..1 + n], x.len()).is_err());
            }
            let mut reserved = y[1..].to_vec();
            reserved[3] |= 192;
            assert!(decode(&reserved, x.len()).is_err());
            let mut bad = y[1..].to_vec();
            bad.push(0);
            assert!(decode(&bad, x.len()).is_err());
        }
    }
}
