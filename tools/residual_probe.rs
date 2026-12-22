//! Experimental block benchmark. Input must be a trusted local Motion archive.
use std::{env, fs, time::Instant};
const ROWS: usize = 1031;
const L: u32 = 1 << 23;
fn num(b: &[u8]) -> usize {
    u32::from_le_bytes(b[..4].try_into().unwrap()) as usize
}
fn blocks(data: &[u8]) -> Vec<&[u8]> {
    let end = data.len() - 40;
    let size = u64::from_le_bytes(data[end..end + 8].try_into().unwrap()) as usize;
    let mut d = &data[end - size..end];
    let count = num(d);
    d = &d[4..];
    for _ in 0..count {
        d = &d[4 + num(d)..];
        d = &d[4 + 4 * num(d)..]
    }
    let mut p = 4;
    let mut v = vec![];
    for _ in 0..num(d) {
        d = &d[4..];
        let n = num(d);
        d = &d[68..];
        let x = &data[p..p + n];
        p += n;
        if matches!(x[0], 0 | 1 | 10 | 15) && n >= 64 {
            v.push(x)
        }
    }
    assert_eq!(p, end - size);
    v
}
// Byte context shared by counting, encoding and decoding. For temporal metadata,
// predict the next source bit position from the previous source end and literal gap.
fn walk(kind: u8, n: usize, mut sym: impl FnMut(usize, u8) -> u8, bypass: bool) -> Option<()> {
    let group = match kind {
        0 => 0,
        1 => 256,
        10 => 512,
        _ => 768,
    };
    if kind != 15 {
        let mut prev = 0;
        for _ in 0..n {
            prev = sym(group + prev, 0) as usize
        }
        return Some(());
    }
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
        let lit = var(1024)?;
        left = left.checked_sub(lit)?;
        let mut prev = 0;
        if bypass {
            sym(ROWS + lit, 0);
        } else {
            for _ in 0..lit {
                prev = sym(group + prev, 0) as usize
            }
        }
        if left == 0 {
            break;
        }
        let mut len = 0u32;
        for j in 0..3 {
            left = left.checked_sub(1)?;
            let b = sym(1026 + j.min(1), 0);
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
            src |= (sym(1028 + j, p) as u32) << (8 * j);
        }
        pos = src.wrapping_add((len + 9) * 8);
    }
    Some(())
}
fn skip(x: &[u8]) -> usize {
    if x[0] == 15 {
        5
    } else {
        1
    }
}
fn tokens(x: &[u8], mut f: impl FnMut(usize)) {
    let mut i = skip(x);
    walk(
        x[0],
        x.len() - i,
        |r, p| {
            let v = x[i];
            i += 1;
            f(r * 256 + v.wrapping_sub(p) as usize);
            v
        },
        false,
    )
    .unwrap();
    assert_eq!(i, x.len())
}
struct Model {
    enc: Vec<(u32, u32)>,
    dec: Vec<u8>,
}
impl Model {
    fn load(path: &str) -> Self {
        let b = fs::read(path).unwrap();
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
    fn encode(&self, x: &[u8], buf: &mut Vec<usize>, fast: bool) -> Vec<u8> {
        buf.clear();
        let mut out = Vec::with_capacity(x.len());
        if fast {
            let mut i = 5;
            walk(
                15,
                x.len() - 5,
                |r, p| {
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
                },
                true,
            )
            .unwrap();
            assert_eq!(i, x.len());
        } else {
            tokens(x, |t| buf.push(t));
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
    fn decode(&self, header: &[u8], n: usize, b: &[u8], fast: bool) -> Option<Vec<u8>> {
        let mut end = b.len().checked_sub(4)?;
        let mut z = num(&b[end..]) as u32;
        if !(L..L * 256).contains(&z) {
            return None;
        }
        let mut v = Vec::with_capacity(n);
        v.extend(header);
        let mut bad = false;
        let mut start = 0;
        walk(
            header[0],
            n - header.len(),
            |r, p| {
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
            },
            fast,
        )?;
        if !bad && end == start && z == L && v.len() == n {
            Some(v)
        } else {
            None
        }
    }
}
fn main() {
    let args: Vec<_> = env::args().collect();
    if args[1] == "count" {
        let mut counts = vec![0u64; ROWS * 256];
        for name in &args[3..] {
            for x in blocks(&fs::read(name).unwrap()) {
                tokens(x, |i| counts[i] += 1)
            }
        }
        fs::write(
            &args[2],
            counts
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        return;
    }
    let fast = args[1] == "fast";
    let models: Vec<_> = args[2].split(',').map(Model::load).collect();
    let mut buf = vec![];
    for name in &args[3..] {
        let data = fs::read(name).unwrap();
        let all = blocks(&data);
        let mut stats = [[0usize; 4]; 16];
        let mut cases = vec![];
        let t = Instant::now();
        for x in all {
            if fast && x[0] != 15 {
                continue;
            }
            let s = &mut stats[x[0] as usize];
            s[0] += x.len();
            let (id, b) = models
                .iter()
                .enumerate()
                .map(|(id, m)| (id, m.encode(x, &mut buf, fast)))
                .min_by_key(|(_, b)| b.len())
                .unwrap();
            // Account for explicit framing (one tag, lengths, checksum allowance).
            let cost = b.len() + skip(x) + 16;
            if cost < x.len() {
                s[1] += x.len() - cost;
                s[2] += x.len();
                s[3] += 1;
                cases.push((x, b, id))
            }
        }
        let enc = t.elapsed().as_secs_f64();
        let t = Instant::now();
        for (x, b, id) in &cases {
            let m = &models[*id];
            assert_eq!(m.decode(&x[..skip(x)], x.len(), b, fast).unwrap(), *x)
        }
        let dt = t.elapsed().as_secs_f64();
        for (x, b, id) in cases.iter().take(32) {
            let m = &models[*id];
            assert!(m
                .decode(&x[..skip(x)], x.len(), &b[..b.len() - 1], fast)
                .is_none())
        }
        println!(
            "{} {} {:.6} {:.6} {:?}",
            name,
            data.len(),
            enc,
            dt,
            [stats[0], stats[1], stats[10], stats[15]]
        );
    }
}
