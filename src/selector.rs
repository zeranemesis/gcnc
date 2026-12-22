use crate::{features::features, weights::*};
use std::io::{Read, Seek, SeekFrom};
fn infer<const N: usize, const M: usize>(
    x: [i32; N],
    a: &[[i32; N]; 12],
    b: &[[i32; 12]; M],
) -> usize {
    let h = a.map(|row| {
        // Inputs are in 0..=256 and trained weights fit i16.
        let base =
            crate::model::selector_dot(row[..8].try_into().unwrap(), x[..8].try_into().unwrap());
        (i64::from(base)
            + row[8..]
                .iter()
                .zip(&x[8..])
                .map(|(&w, &v)| i64::from(w) * i64::from(v))
                .sum::<i64>())
        .max(0)
    });
    let mut best = (i64::MIN, 0);
    for (i, row) in b.iter().enumerate() {
        let score = row.iter().zip(h).map(|(&w, v)| i64::from(w) * v).sum();
        if score > best.0 {
            best = (score, i);
        }
    }
    best.1
}
pub fn delta(x: &[u8]) -> usize {
    if x.len() < 2048 {
        return 0;
    }
    let mut input = [256; 9];
    input[..8].copy_from_slice(&features(&x[..2048]));
    [0, 2, 4][infer(input, &DELTA_A, &DELTA_B)]
}
pub fn fine(paths: &[String]) -> std::io::Result<bool> {
    let mut totals = [0i64; 8];
    let mut n = 0;
    for path in paths {
        let mut f = std::fs::File::open(path)?;
        let size = f.metadata()?.len();
        if size < 2048 {
            continue;
        }
        let mut buf = [0; 2048];
        for i in 0..32 {
            f.seek(SeekFrom::Start(((size - 2048) as u128 * i / 32) as u64))?;
            f.read_exact(&mut buf)?;
            for (s, v) in totals.iter_mut().zip(features(&buf)) {
                *s += i64::from(v);
            }
            n += 1;
        }
    }
    if n == 0 {
        return Ok(false);
    }
    let mut input = [256; 10];
    input[..8].copy_from_slice(&totals.map(|v| (v / n) as i32));
    input[8] = if paths.len() > 1 { 256 } else { 0 };
    Ok(infer(input, &LAYOUT_A, &LAYOUT_B) == 1)
}
