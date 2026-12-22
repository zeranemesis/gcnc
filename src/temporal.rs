//! One-hop temporal matches across bit shifts in entropy-coded video.
//! Only the source bit offset may be unaligned. Output runs start at whole bytes.
const MIN: usize = 9;
const MAX: usize = 1 << 20;
#[inline]
fn octet(x: &[u8], bit: usize) -> u8 {
    let pos = bit >> 3;
    let shift = bit & 7;
    if shift == 0 {
        x[pos]
    } else {
        (x[pos] << shift) | (x[pos + 1] >> (8 - shift))
    }
}
fn var(out: &mut Vec<u8>, mut v: usize) {
    while v >= 128 {
        out.push((v as u8) | 128);
        v >>= 7;
    }
    out.push(v as u8);
}
fn read(b: &mut &[u8]) -> Result<usize, String> {
    let mut v = 0;
    for i in 0..3 {
        let (&x, tail) = b.split_first().ok_or("short temporal length")?;
        *b = tail;
        v |= ((x & 127) as usize) << (7 * i);
        if x < 128 {
            return Ok(v);
        }
    }
    Err("temporal length overflow".into())
}
// Select a bit anchor 00001. The same anchor can be found after arbitrary bit shifts.
#[inline]
fn anchors(x: &[u8], mut hit: impl FnMut(usize, usize)) {
    if x.len() < 8 {
        return;
    }
    for at in 0..=x.len() - 8 {
        let b = u64::from_be_bytes(x[at..at + 8].try_into().unwrap());
        let mut marks = (!(b | (b << 1) | (b << 2) | (b << 3)) & (b << 4)) >> 56;
        while marks != 0 {
            let shift = 7 - marks.trailing_zeros() as usize;
            let key = ((b << (shift + 5)) >> 32) as u32;
            hit(
                at * 8 + shift,
                (key.wrapping_mul(0x9e3779b1) >> 18) as usize,
            );
            marks &= marks - 1;
        }
    }
}
pub fn encode(base: &[u8], x: &[u8], rid: u32, limit: usize) -> Option<Vec<u8>> {
    if !(512..=MAX).contains(&x.len()) || !(512..=MAX).contains(&base.len()) {
        return None;
    }
    let mut lut = vec![u32::MAX; 16384];
    anchors(base, |bit, k| lut[k] = bit as u32);
    let mut out = vec![15];
    out.extend(rid.to_le_bytes());
    let mut cursor = 0;
    anchors(x, |bit, k| {
        let mut at = bit / 8;
        if at < cursor || at + MIN > x.len() || lut[k] == u32::MAX {
            return;
        }
        let Some(mut src) = (lut[k] as usize).checked_sub(bit & 7) else {
            return;
        };
        if src + MIN * 8 > base.len() * 8 {
            return;
        }
        let mut end = at;
        let max = x.len().min(at + base.len() - src.div_ceil(8));
        while end < max && x[end] == octet(base, src + (end - at) * 8) {
            end += 1
        }
        if end < at + 4 {
            return;
        }
        while at > cursor && src >= 8 && x[at - 1] == octet(base, src - 8) {
            src -= 8;
            at -= 1
        }
        if end - at < MIN {
            return;
        }
        var(&mut out, at - cursor);
        out.extend_from_slice(&x[cursor..at]);
        var(&mut out, end - at - MIN);
        out.extend_from_slice(&(src as u32).to_le_bytes()[..3]);
        cursor = end;
    });
    if cursor == 0 {
        return None;
    }
    if cursor < x.len() {
        var(&mut out, x.len() - cursor);
        out.extend_from_slice(&x[cursor..]);
    }
    (out.len() < limit).then_some(out)
}
pub fn restore(bytes: &[u8], base: &[u8], n: usize) -> Result<Vec<u8>, String> {
    if !(512..=MAX).contains(&n) || !(512..=MAX).contains(&base.len()) {
        return Err("invalid temporal size".into());
    }
    let expanded;
    let bytes = if bytes.first() == Some(&16) {
        expanded = crate::positions::expand(bytes, n).ok_or("bad compact metadata")?;
        expanded.as_slice()
    } else {
        bytes
    };
    let mut b = bytes.get(5..).ok_or("short temporal record")?;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let lit = read(&mut b)?;
        if lit > n - out.len() || lit > b.len() {
            return Err("bad temporal literal".into());
        }
        out.extend_from_slice(&b[..lit]);
        b = &b[lit..];
        if out.len() == n {
            break;
        }
        let len = read(&mut b)? + MIN;
        if len > n - out.len() || b.len() < 3 {
            return Err("bad temporal match".into());
        }
        let src = u32::from_le_bytes([b[0], b[1], b[2], 0]) as usize;
        b = &b[3..];
        if src + len * 8 > base.len() * 8 {
            return Err("bad temporal offset".into());
        }
        if src & 7 == 0 {
            out.extend_from_slice(&base[src / 8..src / 8 + len])
        } else {
            for i in 0..len {
                out.push(octet(base, src + 8 * i))
            }
        }
    }
    if !b.is_empty() {
        return Err("trailing temporal bytes".into());
    }
    Ok(out)
}
#[test]
fn phases() {
    let mut state = 12345u32;
    let base: Vec<u8> = (0..33000)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        })
        .collect();
    for shift in 0..8 {
        let mut x: Vec<_> = (0..32000).map(|i| octet(&base, i * 8 + shift)).collect();
        x[17] ^= 1;
        x[1800] ^= 128;
        x[31999] ^= 7;
        let y = encode(&base, &x, 5, x.len()).unwrap();
        assert!(y.len() < 256);
        assert_eq!(restore(&y, &base, x.len()).unwrap(), x);
        for i in 0..y.len() {
            assert!(restore(&y[..i], &base, x.len()).is_err())
        }
    }
}

// Each frame can use either of the preceding two unique scans in a batch.
// Minimise the exact record sizes with a 2-bit history of independent frames.
pub fn choose(costs: &[[usize; 3]]) -> Vec<usize> {
    let mut scores = [usize::MAX; 4];
    scores[0] = 0;
    let mut path = Vec::new();
    for cost in costs {
        let mut layer = [(0, 0); 4];
        let mut next = [usize::MAX; 4];
        for (state, &score) in scores.iter().enumerate() {
            if score == usize::MAX {
                continue;
            }
            for (d, &c) in cost.iter().enumerate() {
                if c == usize::MAX || (d > 0 && state & (1 << (d - 1)) == 0) {
                    continue;
                }
                let key = (state << 1) & 2 | usize::from(d == 0);
                let candidate = score + c;
                if candidate < next[key] {
                    next[key] = candidate;
                    layer[key] = (state, d)
                }
            }
        }
        path.push(layer);
        scores = next;
    }
    let mut k = (0..4).min_by_key(|&j| scores[j]).unwrap();
    let mut choices = vec![0; costs.len()];
    for i in (0..costs.len()).rev() {
        (k, choices[i]) = path[i][k];
    }
    choices
}
#[test]
fn no_chains() {
    let inf = usize::MAX;
    assert_eq!(
        choose(&[[10, inf, inf], [10, 8, inf], [10, 1, 6]]),
        vec![0, 0, 1]
    );
    assert_eq!(
        choose(&[[10, inf, inf], [10, 3, inf], [10, 1, 2]]),
        vec![0, 1, 2]
    );
}
