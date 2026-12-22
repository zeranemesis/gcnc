//! Content anchors are advice only. Actual archive references always use SHA-256.
use std::{collections::HashSet, fs::File, io::Read};
fn anchors(mut f: File) -> std::io::Result<HashSet<u64>> {
    let mut buf = vec![0; 1 << 20];
    let mut fp = 0u64;
    let mut set = HashSet::new();
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        for &b in &buf[..n] {
            fp = (fp << 1).wrapping_add(crate::dedup::GEAR[b as usize]);
            if fp >> 50 == 0 {
                set.insert(fp);
            }
        }
        if set.len() >= 65536 {
            break;
        }
    }
    Ok(set)
}
pub fn groups(paths: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if paths.len() < 2 {
        return Err("provide at least two images".into());
    }
    let mut all = Vec::new();
    for p in paths {
        all.push(anchors(File::open(p)?)?);
    }
    let mut pairs = Vec::new();
    for (i, s) in all.iter().enumerate() {
        for (j, t) in all.iter().enumerate().take(i) {
            let n = s.intersection(t).count();
            let score = 1000 * n / s.len().min(t.len()).max(1);
            if n >= 16 && score >= 50 {
                pairs.push((score, j, i));
            }
        }
    }
    pairs.sort_unstable_by_key(|&(score, j, i)| (std::cmp::Reverse(score), j, i));
    println!(
        "{} suggested pairs (common anchors relative to smaller set)",
        pairs.len()
    );
    for (score, j, i) in pairs {
        println!(
            "{}.{:01}%  {:?}  {:?}",
            score / 10,
            score % 10,
            paths[j],
            paths[i]
        );
    }
    Ok(())
}
