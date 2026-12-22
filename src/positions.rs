//! GC10 record 16. The literal stream grows forward, rANS metadata backward.
//! The low 31 bits following the base ID give the original record length.
//! The high bit selects the empirical table instead of the neural table.
use std::sync::OnceLock;
const ROWS: usize = 7;
const L: u32 = 1 << 23;
pub const WEIGHTS: &[u8; 7168] = include_bytes!("../training/positions.bin");
fn models() -> &'static [Model; 2] {
    static M: OnceLock<[Model; 2]> = OnceLock::new();
    M.get_or_init(|| [Model::load(&WEIGHTS[..3584]), Model::load(&WEIGHTS[3584..])])
}
// Rows 0..3 emit run lengths, 4..6 emit source position residuals.
// Values >= ROWS indicate a literal copy and never index a model.
fn walk(n: usize, mut sym: impl FnMut(usize, u8) -> u8) -> Option<()> {
    let mut left = n;
    let mut pos = 0u32;
    while left > 0 {
        let mut var = |ctx: usize| -> Option<usize> {
            let mut v = 0;
            for j in 0..3 {
                left = left.checked_sub(1)?;
                let b = sym(ctx + j.min(1), 0);
                v |= ((b & 127) as usize) << (j * 7);
                if b < 128 {
                    return Some(v);
                }
            }
            None
        };
        let lit = var(0)?;
        left = left.checked_sub(lit)?;

        sym(ROWS + lit, 0);
        if left == 0 {
            break;
        }
        let mut len = 0u32;
        for j in 0..3 {
            left = left.checked_sub(1)?;
            let b = sym(2 + j.min(1), 0);
            len |= ((b & 127) as u32) << (j * 7);
            if b < 128 {
                break;
            }
            if j == 2 {
                return None;
            }
        }
        left = left.checked_sub(3)?;
        let pred = pos.wrapping_add(lit as u32 * 8);
        let mut src = 0u32;
        for j in 0..3 {
            let p = (pred.wrapping_sub(src) >> (8 * j)) as u8;
            src |= (sym(4 + j, p) as u32) << (8 * j);
        }
        pos = src.wrapping_add((len + 9) * 8);
    }
    Some(())
}
struct Model {
    enc: Vec<(u32, u32)>,
    dec: Vec<u8>,
}
impl Model {
    fn load(b: &[u8]) -> Self {
        assert_eq!(b.len(), ROWS * 512);
        let mut enc = vec![];
        let mut dec = vec![];
        for row in b.chunks_exact(512) {
            let mut c = 0;
            for (i, p) in row.chunks_exact(2).enumerate() {
                let f = u16::from_le_bytes([p[0], p[1]]) as u32;
                assert!(f > 0);
                enc.push((c, f));
                c += f;
                dec.resize(dec.len() + f as usize, i as u8)
            }
            assert_eq!(c, 4096)
        }
        Self { enc, dec }
    }
    fn encode(&self, x: &[u8], buf: &mut Vec<usize>) -> Vec<u8> {
        buf.clear();
        let mut out = Vec::with_capacity(x.len());
        {
            let mut i = 5;
            walk(x.len() - 5, |r, p| {
                if r >= ROWS {
                    let n = r - ROWS;
                    out.extend_from_slice(&x[i..i + n]);
                    i += n;
                    return 0;
                }
                let v = x[i];
                i += 1;
                buf.push(r * 256 + v.wrapping_sub(p) as usize);
                v
            })
            .unwrap();
            assert_eq!(i, x.len());
        }
        let mut z = L;

        for &i in buf.iter().rev() {
            let (c, f) = self.enc[i];
            while z >= ((L >> 12) << 8) * f {
                out.push(z as u8);
                z >>= 8
            }
            z = (z / f << 12) + z % f + c;
        }
        out.extend(z.to_le_bytes());
        out
    }
    fn decode(&self, header: &[u8], n: usize, b: &[u8]) -> Option<Vec<u8>> {
        let mut end = b.len().checked_sub(4)?;
        let mut z = u32::from_le_bytes(b[end..].try_into().ok()?);
        if !(L..L * 256).contains(&z) {
            return None;
        }
        let mut v = Vec::with_capacity(n);
        v.extend(header);
        let mut bad = false;
        let mut start = 0;
        walk(n - header.len(), |r, p| {
            if r >= ROWS {
                let len = r - ROWS;
                if start + len > end {
                    bad = true;
                    return 0;
                }
                v.extend_from_slice(&b[start..start + len]);
                start += len;
                return 0;
            }
            let slot = z & 4095;
            let s = self.dec[r * 4096 + slot as usize];
            let (c, f) = self.enc[r * 256 + s as usize];
            z = (z >> 12) * f + slot - c;
            while z < L {
                if end == start {
                    bad = true;
                    return 0;
                }
                end -= 1;
                z = (z << 8) | b[end] as u32
            }
            let a = s.wrapping_add(p);
            v.push(a);
            a
        })?;
        if !bad && end == start && z == L && v.len() == n {
            Some(v)
        } else {
            None
        }
    }
}

pub fn compact(x: Vec<u8>) -> Vec<u8> {
    if x.len() < 64 {
        return x;
    }
    let mut buf = Vec::new();
    let (id, stream) = models()
        .iter()
        .enumerate()
        .map(|(i, m)| (i, m.encode(&x, &mut buf)))
        .min_by_key(|(_, v)| v.len())
        .unwrap();
    if stream.len() + 9 >= x.len() {
        return x;
    }
    let mut out = Vec::with_capacity(stream.len() + 9);
    out.push(16);
    out.extend_from_slice(&x[1..5]);
    out.extend(((x.len() as u32) | ((id as u32) << 31)).to_le_bytes());
    out.extend(stream);
    out
}
pub fn expand(x: &[u8], limit: usize) -> Option<Vec<u8>> {
    let field = u32::from_le_bytes(x.get(5..9)?.try_into().ok()?);
    let len = (field & 0x7fff_ffff) as usize;
    if len < 64 || len > limit || limit > 1 << 20 || x.len() >= len {
        return None;
    }
    let mut head = [15; 5];
    head[1..].copy_from_slice(&x[1..5]);
    models()[(field >> 31) as usize].decode(&head, len, &x[9..])
}
#[test]
fn metadata_round_trip() {
    let mut x = vec![15, 1, 0, 0, 0];
    for j in 0u32..80 {
        x.extend([2, 4, 7, 0]);
        x.extend_from_slice(&(88 * j + 16).to_le_bytes()[..3]);
    }
    let y = compact(x.clone());
    assert_eq!(y[0], 16);
    assert_eq!(expand(&y, 880), Some(x));
    assert!(expand(&y, 64).is_none());
    for len in 0..y.len() {
        assert!(expand(&y[..len], 880).is_none())
    }
}
