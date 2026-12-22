pub fn features(x: &[u8]) -> [i32; 8] {
    let mut counts = [0; 8];
    let mut seen = [false; 256];
    for i in 4..x.len() {
        let b = x[i];
        counts[0] += i32::from(b == 0);
        for (j, k) in [1, 2, 4].into_iter().enumerate() {
            let d = b.wrapping_sub(x[i - k]);
            counts[1 + j] += i32::from(d == 0);
            counts[4 + j] += i32::from(d.wrapping_add(4) <= 8);
        }
        seen[b as usize] = true;
    }
    for v in &mut counts[..7] {
        *v = *v * 256 / (x.len() - 4) as i32;
    }
    counts[7] = seen.iter().filter(|&&b| b).count() as i32;
    counts
}
