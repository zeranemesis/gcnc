//! GCR1 (64 sectors per row) or GCR2 (32 sectors per row): magic, LE64 length, archive SHA256, then per tile block hashes,
//! P rows, Q rows. Final SHA256 covers everything preceding it.
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Seek, Write},
    path::Path,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const B: usize = 16384;
const TILE: usize = B * 64 * 16;
fn double(x: u8) -> u8 {
    (x << 1) ^ ((x >> 7) * 0x1d)
}
fn mul(mut x: u8, mut y: u8) -> u8 {
    let mut z = 0;
    while y != 0 {
        if y & 1 != 0 {
            z ^= x;
        }
        x = double(x);
        y >>= 1;
    }
    z
}
fn coeff(i: usize) -> u8 {
    (0..i).fold(1, |x, _| double(x))
}
fn hash(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

// Interleave adjacent sectors across rows. Reverse Horner evaluation
// assigns coefficient 2^(sector / rows) to each sector in Q.
// Each row is completely independent and computed in parallel across threads.
fn parity(data: &[u8], rows: usize) -> Vec<u8> {
    let threads = crate::default_threads();
    let stripe_len = rows * B;
    let per_row: Vec<(Vec<u8>, Vec<u8>)> = crate::format::parallel_map(rows, threads, |row| {
        let mut p = vec![0u8; B];
        let mut q = vec![0u8; B];
        let row_off = row * B;
        for stripe in data.chunks(stripe_len).rev() {
            if row_off < stripe.len() {
                let slice = &stripe[row_off..stripe.len().min(row_off + B)];
                for ((a, b), &x) in p.iter_mut().zip(q.iter_mut()).zip(slice) {
                    *a ^= x;
                    *b = double(*b) ^ x;
                }
                for b in &mut q[slice.len()..] {
                    *b = double(*b);
                }
            } else {
                for b in &mut q {
                    *b = double(*b);
                }
            }
        }
        (p, q)
    });
    let mut pq = Vec::with_capacity(2 * rows * B);
    for (p, _) in &per_row {
        pq.extend_from_slice(p);
    }
    for (_, q) in &per_row {
        pq.extend_from_slice(q);
    }
    pq
}

fn sector_hashes(data: &[u8]) -> Vec<u8> {
    let blocks = data.len().div_ceil(B);
    let hashes = crate::format::parallel_map(blocks, crate::default_threads(), |i| {
        hash(&data[i * B..(i * B + B).min(data.len())])
    });
    let mut out = Vec::with_capacity(blocks * 32);
    for h in hashes {
        out.extend_from_slice(&h);
    }
    out
}
fn recover(
    data: &mut [u8],
    present: usize,
    hashes: &[u8],
    pq: &[u8],
    rows: usize,
) -> Result<usize> {
    let mut missing = vec![Vec::new(); rows];
    let mut count = 0;
    let blocks = data.len().div_ceil(B);
    let actual_hashes = crate::format::parallel_map(blocks, crate::default_threads(), |i| {
        let start = i * B;
        let end = (start + B).min(data.len());
        if end > present {
            None
        } else {
            Some(hash(&data[start..end]))
        }
    });
    for (i, b) in data.chunks_mut(B).enumerate() {
        let ok = actual_hashes[i]
            .as_ref()
            .is_some_and(|h| h[..] == hashes[i * 32..][..32]);
        if !ok {
            let v = &mut missing[i % rows];
            if v.len() == 2 {
                return Err("more than two damaged sectors in one recovery row".into());
            }
            v.push(i);
            b.fill(0);
            count += 1;
        }
    }
    if count == 0 {
        return Ok(0);
    }
    let mut delta = parity(data, rows);
    for (d, x) in delta.iter_mut().zip(pq) {
        *d ^= *x;
    }
    let (p, q) = delta.split_at(rows * B);
    for (row, v) in missing.iter().enumerate() {
        if v.is_empty() {
            continue;
        }
        let a = v[0];
        let len = B.min(data.len() - a * B);
        let start = row * B;
        if v.len() == 1 {
            data[a * B..][..len].copy_from_slice(&p[start..][..len]);
        } else {
            let b = v[1];
            let cb = coeff(b / rows);
            let divisor = coeff(a / rows) ^ cb;
            let inv = (1..=255)
                .find(|&x| mul(x, divisor) == 1)
                .ok_or("invalid recovery coefficients")?;
            let lut = |k| std::array::from_fn::<_, 256, _>(|x| mul(k, x as u8));
            let l = lut(inv);
            let r = lut(mul(inv, cb));
            for j in 0..len {
                let s = p[start + j];
                let x = l[q[start + j] as usize] ^ r[s as usize];
                data[a * B + j] = x;
                if b * B + j < data.len() {
                    data[b * B + j] = s ^ x;
                }
            }
        }
        for &i in v {
            if hash(&data[i * B..data.len().min((i + 1) * B)]) != hashes[i * 32..][..32] {
                return Err("sector recovery failed".into());
            }
        }
    }
    Ok(count)
}
fn size(n: u64, width: u64) -> Result<u64> {
    let blocks = n.div_ceil(B as u64);
    (76 + blocks * 32)
        .checked_add(blocks.div_ceil(width) * (2 * B) as u64)
        .ok_or("invalid length".into())
}
fn inspect(f: &mut File) -> Result<(u64, [u8; 32], usize)> {
    f.rewind()?;
    let mut head = [0; 44];
    f.read_exact(&mut head)?;
    let n = u64::from_le_bytes(head[4..12].try_into()?);
    let width = match &head[..4] {
        b"GCR1" => 64,
        b"GCR2" => 32,
        _ => return Err("unknown recovery format".into()),
    };
    if n == 0 || size(n, width)? != f.metadata()?.len() {
        return Err("invalid recovery file".into());
    }
    let mut h = Sha256::new();
    h.update(head);
    let mut left = size(n, width)? - 76;
    let mut buf = vec![0; 256 * 1024];
    while left > 0 {
        let k = left.min(buf.len() as u64) as usize;
        f.read_exact(&mut buf[..k])?;
        h.update(&buf[..k]);
        left -= k as u64;
    }
    let mut trailer = [0; 32];
    f.read_exact(&mut trailer)?;
    if h.finalize()[..] != trailer {
        return Err("recovery checksum mismatch".into());
    }
    f.rewind()?;
    f.read_exact(&mut head)?;
    Ok((n, head[12..].try_into()?, width as usize))
}
pub(crate) fn protect(src: &mut File, out: &mut File) -> Result<()> {
    write_protection(src, out, false)
}
fn write_protection(src: &mut File, out: &mut File, strong: bool) -> Result<()> {
    let width = if strong { 32 } else { 64 };
    let before = crate::integrity::verify_file(src, None)?;
    src.rewind()?;
    let n = src.metadata()?.len();
    let mut h = Sha256::new();
    let mut file = Sha256::new();
    let mut emit = |x: &[u8]| -> Result<()> {
        h.update(x);
        out.write_all(x)?;
        Ok(())
    };
    emit(if strong { b"GCR2" } else { b"GCR1" })?;
    emit(&n.to_le_bytes())?;
    let mut digest = [0; 32];
    for (i, x) in digest.iter_mut().enumerate() {
        *x = u8::from_str_radix(&before[2 * i..][..2], 16)?;
    }
    emit(&digest)?;
    let mut left = n;
    let mut buf = vec![0; TILE];
    while left > 0 {
        let k = left.min(TILE as u64) as usize;
        let data = &mut buf[..k];
        src.read_exact(data)?;
        file.update(&*data);
        let sums = sector_hashes(data);
        emit(&sums)?;
        emit(&parity(data, k.div_ceil(width * B)))?;
        left -= k as u64;
    }
    if file.finalize()[..] != digest || src.read(&mut [0])? != 0 {
        return Err("archive changed".into());
    }
    out.write_all(&h.finalize())?;
    out.sync_all()?;
    if inspect(out)? != (n, digest, width) {
        return Err("recovery readback failed".into());
    }
    Ok(())
}
pub(crate) fn repair(src: &mut File, side: &mut File, out: &mut File) -> Result<()> {
    let (n, digest, width) = inspect(side)?;
    src.rewind()?;
    let mut have = src.metadata()?.len();
    if have > n {
        return Err("archive longer than expected".into());
    }
    let mut left = n;
    let mut total = 0u64;
    let mut buf = vec![0; TILE];
    while left > 0 {
        let k = left.min(TILE as u64) as usize;
        let rows = k.div_ceil(width * B);
        let mut sums = vec![0; k.div_ceil(B) * 32];
        let mut pq = vec![0; rows * 2 * B];
        side.read_exact(&mut sums)?;
        side.read_exact(&mut pq)?;
        let len = have.min(k as u64) as usize;
        src.read_exact(&mut buf[..len])?;
        total += recover(&mut buf[..k], len, &sums, &pq, rows)? as u64;
        out.write_all(&buf[..k])?;
        left -= k as u64;
        have -= len as u64;
    }
    out.sync_all()?;
    let expected = digest
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    crate::integrity::verify_file(out, Some(&expected))?;
    println!("repaired sectors {total}");
    Ok(())
}
pub fn run(args: &[String]) -> Result<()> {
    let fix = args[1] == "repair";
    if args.len() != if fix { 5 } else { 4 } {
        return Err("incorrect recovery arguments".into());
    }
    let mut src = File::open(&args[2])?;
    let path = Path::new(args.last().unwrap());
    if path.try_exists()? {
        return Err("destination exists".into());
    }
    let mut tmp = tempfile::NamedTempFile::new_in(crate::temp_dir_for(path))?;
    if fix {
        repair(&mut src, &mut File::open(&args[3])?, tmp.as_file_mut())?
    } else {
        if args[1] == "protect-strong" {
            write_protection(&mut src, tmp.as_file_mut(), true)?
        } else {
            protect(&mut src, tmp.as_file_mut())?
        }
    }
    tmp.persist_noclobber(path)?;
    Ok(())
}
#[test]
fn interleaved_damage() {
    for n in [13, B * 63 + 7, B * 64 + 1, TILE - 13] {
        let original: Vec<_> = (0..n)
            .map(|i| (i.wrapping_mul(37) ^ (i / B)) as u8)
            .collect();
        let rows = n.div_ceil(B * 64);
        let sums: Vec<u8> = original.chunks(B).flat_map(hash).collect();
        let pq = parity(&original, rows);
        let mut x = original.clone();
        let start = n.div_ceil(B).saturating_sub(2 * rows) * B;
        if start > 0 {
            assert!(recover(&mut x, start - 1, &sums, &pq, rows).is_err());
            x.copy_from_slice(&original);
        }
        x[start..].fill(0);
        recover(&mut x, start, &sums, &pq, rows).unwrap();
        assert_eq!(x, original);
        if n > 2 * rows * B {
            for j in 0..3 {
                x[j * rows * B] ^= 42;
            }
            assert!(recover(&mut x, n, &sums, &pq, rows).is_err());
        }
    }
}

#[test]
fn parallel_parity_matches_scalar_reference() {
    fn scalar_parity(data: &[u8], rows: usize) -> Vec<u8> {
        let mut pq = vec![0; 2 * rows * B];
        let (p, q) = pq.split_at_mut(rows * B);
        for stripe in data.chunks(rows * B).rev() {
            for ((a, b), &x) in p.iter_mut().zip(q.iter_mut()).zip(stripe) {
                *a ^= x;
                *b = double(*b) ^ x;
            }
        }
        pq
    }
    for n in [1, 13, B, B * 2 + 7, B * 64 + 1, B * 130 + 99] {
        let data: Vec<u8> = (0..n)
            .map(|i| (i.wrapping_mul(73) ^ (i >> 5)) as u8)
            .collect();
        let rows = n.div_ceil(B * 64);
        assert_eq!(parity(&data, rows), scalar_parity(&data, rows), "n={n}");
    }
}
#[test]
fn stronger_parity_covers_a_longer_burst() {
    let data: Vec<_> = (0..TILE)
        .map(|i| (i.wrapping_mul(257) >> 3) as u8)
        .collect();
    let hashes = sector_hashes(&data);
    for width in [32, 64] {
        let rows = TILE / (width * B);
        let pq = parity(&data, rows);
        let mut damaged = data.clone();
        damaged[..48 * B].fill(0);
        let outcome = recover(&mut damaged, TILE, &hashes, &pq, rows);
        if width == 32 {
            assert_eq!(outcome.unwrap(), 48);
            assert_eq!(data, damaged);
        } else {
            assert!(outcome.is_err());
        }
    }
}
