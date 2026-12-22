//! Lossless prediction of big-endian signed 16-bit samples, including AST streams.
//! Each packet chooses a fixed predictor and a Rice parameter or stores the words.
//! Arithmetic wraps modulo 65536. An odd tail byte is always copied verbatim.
const MAX: usize = 1 << 20;
const PACKET: usize = 256;
#[inline]
fn prediction(order: u8, a: u16, b: u16, c: u16) -> u16 {
    match order {
        0 => 0,
        1 => a,
        2 => a.wrapping_mul(2).wrapping_sub(b),
        _ => a.wrapping_sub(b).wrapping_mul(3).wrapping_add(c),
    }
}
#[inline]
fn fold(x: u16) -> u16 {
    (x << 1) ^ ((x as i16 >> 15) as u16)
}
fn candidate(x: &[u8]) -> bool {
    let mut total = 0u32;
    let mut last = 0;
    for b in x[..512].chunks_exact(2) {
        let v = u16::from_be_bytes([b[0], b[1]]);
        total += fold(v.wrapping_sub(last)) as u32;
        last = v
    }
    total < 256 * 16000
}
pub fn encode(x: &[u8], limit: usize) -> Option<Vec<u8>> {
    let mut best = aligned(x, limit);
    // Content-defined chunks can start halfway through a 16-bit word.
    if x.len() > 1024 && x.len() <= MAX {
        let target = best.as_ref().map_or(limit, Vec::len);
        if let Some(mut v) = aligned(&x[1..], target.saturating_sub(1)) {
            v[0] = 18;
            v.insert(1, x[0]);
            best = Some(v)
        }
    }
    best
}
fn aligned(x: &[u8], limit: usize) -> Option<Vec<u8>> {
    if !(1024..=MAX).contains(&x.len()) || limit < x.len() / 4 || !candidate(x) {
        return None;
    }
    let mut out = Vec::with_capacity(x.len());
    out.push(17);
    let (mut a, mut b, mut c) = (0u16, 0u16, 0u16);
    for part in x[..x.len() & !1].chunks(2 * PACKET) {
        let count = part.len() / 2;
        let mut errors = [[0u16; PACKET]; 4];
        let mut sums = [0u32; 4];
        for (i, p) in part.chunks_exact(2).enumerate() {
            let v = u16::from_be_bytes([p[0], p[1]]);
            for j in 0..4 {
                let e = fold(v.wrapping_sub(prediction(j as u8, a, b, c)));
                errors[j][i] = e;
                sums[j] += e as u32;
            }
            (a, b, c) = (v, a, b)
        }
        let order = (0..4).min_by_key(|&j| sums[j]).unwrap();
        let k = (sums[order] / count as u32).max(1).ilog2().min(15);
        let at = out.len();
        out.push((order as u8) << 4 | k as u8);
        let mut acc = 0u64;
        let mut bits = 0;
        for &v in &errors[order][..count] {
            let q = (v as u32) >> k;
            // 15 zero bits followed by the full residual escape long unary runs.
            let (code, width) = if q >= 15 {
                ((v as u64) << 15, 31)
            } else {
                ((1 | (((v as u64) & ((1 << k) - 1)) << 1)) << q, q + 1 + k)
            };
            acc |= code << bits;
            bits += width;
            while bits >= 8 {
                out.push(acc as u8);
                acc >>= 8;
                bits -= 8;
            }
        }
        if bits > 0 {
            out.push(acc as u8)
        }
        if out.len() - at >= part.len() + 1 {
            out.truncate(at);
            out.push(255);
            out.extend(part)
        }
        if out.len() >= limit {
            return None;
        }
    }
    if x.len() % 2 == 1 {
        out.push(x[x.len() - 1])
    }
    (out.len() < limit).then_some(out)
}
pub fn shifted(data: &[u8], n: usize) -> Result<Vec<u8>, String> {
    let (&first, rest) = data.split_first().ok_or("short shifted PCM")?;
    if !(1025..=MAX).contains(&n) {
        return Err("invalid shifted PCM length".into());
    }
    let mut x = decode(rest, n - 1)?;
    x.insert(0, first);
    Ok(x)
}
pub fn decode(mut data: &[u8], n: usize) -> Result<Vec<u8>, String> {
    if !(1024..=MAX).contains(&n) {
        return Err("invalid PCM length".into());
    }
    let mut out = Vec::with_capacity(n);
    let (mut a, mut b, mut c) = (0u16, 0u16, 0u16);
    while out.len() < n & !1 {
        let (&mode, rest) = data.split_first().ok_or("short PCM header")?;
        data = rest;
        let count = ((n - out.len()) / 2).min(PACKET);
        if mode == 255 {
            let (raw, rest) = data.split_at_checked(count * 2).ok_or("short PCM packet")?;
            for p in raw.chunks_exact(2) {
                (a, b, c) = (u16::from_be_bytes([p[0], p[1]]), a, b)
            }
            out.extend(raw);
            data = rest;
            continue;
        }
        if mode >= 64 {
            return Err("invalid PCM predictor".into());
        }
        let k = mode & 15;
        let mut bits = 0usize;
        for _ in 0..count {
            let pos = bits / 8;
            let mut word = [0u8; 8];
            if let Some(chunk) = data.get(pos..pos + 8) {
                word.copy_from_slice(chunk)
            } else {
                let tail = data.get(pos..).ok_or("short PCM bits")?;
                word[..tail.len()].copy_from_slice(tail);
            }
            let v = u64::from_le_bytes(word) >> (bits & 7);
            let q = v.trailing_zeros();
            let e = if q >= 15 {
                bits += 31;
                (v >> 15) & 65535
            } else {
                bits += q as usize + 1 + k as usize;
                ((q as u64) << k) | ((v >> (q + 1)) & ((1 << k) - 1))
            };
            if e > 65535 || bits > data.len() * 8 {
                return Err("bad PCM residual".into());
            }
            let delta = (e as u16 >> 1) ^ 0u16.wrapping_sub(e as u16 & 1);
            let sample = prediction(mode >> 4, a, b, c).wrapping_add(delta);
            out.extend(sample.to_be_bytes());
            (a, b, c) = (sample, a, b);
        }
        if bits % 8 != 0 && data[bits / 8] >> (bits % 8) != 0 {
            return Err("PCM padding".into());
        }
        data = &data[bits.div_ceil(8)..];
    }
    if data.len() != n % 2 {
        return Err("PCM termination".into());
    }
    out.extend(data);
    Ok(out)
}
#[test]
fn roundtrip() {
    let mut x = vec![];
    for i in 0..1601u32 {
        let y = if (512..1024).contains(&i) {
            i.wrapping_mul(0x9e3779b9) >> 16
        } else {
            i * i
        };
        x.extend((y as u16).to_be_bytes())
    }
    for n in [1024, 1025, 2048, 3072, 3201, 3202] {
        let v = aligned(&x[..n], n + 1).unwrap();
        assert_eq!(decode(&v[1..], n).unwrap(), x[..n]);
        for t in 1..v.len() {
            assert!(decode(&v[1..t], n).is_err())
        }
        let mut bad = v[1..].to_vec();
        bad[0] = 64;
        assert!(decode(&bad, n).is_err());
    }
}

#[test]
fn odd_alignment() {
    let mut x = vec![42];
    for i in 0..2000u16 {
        x.extend(i.to_be_bytes())
    }
    let v = encode(&x, x.len()).unwrap();
    // A linear ramp is also predictable in swapped byte order.
    assert_eq!(v[0], 17);
    assert_eq!(decode(&v[1..], x.len()).unwrap(), x);
    let mut x = vec![42];
    let mut seed = 171u32;
    for _ in 0..2000 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        x.extend(((seed >> 24) as u16).to_be_bytes());
    }
    let v = encode(&x, x.len()).unwrap();
    assert_eq!(v[0], 18);
    assert_eq!(shifted(&v[1..], x.len()).unwrap(), x);
    assert!(shifted(&[], x.len()).is_err());
}
