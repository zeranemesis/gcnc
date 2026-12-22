//! Isolate THP JPEG scans before global deduplication. No decoder changes.
//! Hints never rewrite source bytes. Only consecutive packets are accepted.
use crate::assets::{Container, Kind, Map, Piece};
use std::collections::HashSet;
fn packet(x: &[u8], i: usize) -> Option<(usize, usize)> {
    if i < 8 || !x.get(i..)?.starts_with(&[255, 216, 255, 219]) {
        return None;
    }
    let n = u32::from_be_bytes(x[i - 8..i - 4].try_into().ok()?) as usize;
    if !(1024..=1024 * 1024).contains(&n) {
        return None;
    }
    let b = x.get(i..i + n)?;
    if !b[n - 8..].windows(2).any(|s| s == [255, 217]) {
        return None;
    }
    let mut j = 2;
    while j + 4 <= n.min(4096) && b[j] == 255 {
        let marker = b[j + 1];
        let len = u16::from_be_bytes([b[j + 2], b[j + 3]]) as usize;
        if len < 2 {
            return None;
        }
        j += 2 + len;
        if marker == 218 && j + 8 < n {
            return Some((i + j, i + n));
        }
    }
    None
}
fn plain(start: usize, end: usize) -> Piece {
    Piece {
        start,
        end,
        kind: Kind::Audio,
        container: Container::None,
        video: vec![],
    }
}
pub fn split(map: &mut Map, x: &[u8]) -> HashSet<usize> {
    let mut bodies = HashSet::new();
    let mut runs = Vec::<Vec<(usize, usize, usize)>>::new();
    let mut at = 8;
    while at < x.len() {
        let Some(d) = x[at..].iter().position(|&b| b == 255) else {
            break;
        };
        at += d;
        if let Some((scan, end)) = packet(x, at) {
            if runs.last().is_none_or(|r| at - r.last().unwrap().2 > 16384) {
                runs.push(Vec::new());
            }
            runs.last_mut().unwrap().push((at, scan, end));
            at = end;
        } else {
            at += 1;
        }
    }
    runs.retain(|r| r.len() >= 4);
    if runs.is_empty() {
        return bodies;
    }
    let mut out = Vec::new();
    let mut parts = std::mem::take(&mut map.parts).into_iter().peekable();
    let mut cursor = 0;
    for run in runs {
        let start = run[0].0;
        while parts.peek().is_some_and(|p| p.end <= start) {
            let p = parts.next().unwrap();
            if p.start < cursor {
                if p.end > cursor {
                    out.push(plain(cursor, p.end));
                }
            } else {
                out.push(p);
            }
            cursor = out.last().map_or(cursor, |p| cursor.max(p.end));
        }
        for (i, scan, end) in run {
            if cursor < i {
                out.push(plain(cursor, i))
            }
            out.push(plain(i, scan));
            out.push(plain(scan, end));
            bodies.insert(scan);
            cursor = end;
        }
    }
    for p in parts {
        if p.start >= cursor {
            out.push(p)
        } else if p.end > cursor {
            out.push(plain(cursor, p.end))
        }
    }
    map.parts = out;
    bodies
}
#[test]
fn partition() {
    let mut x = vec![0; 32000];
    for i in [20, 1500, 3000, 5000, 24000, 26000, 28000, 30000] {
        x[i - 8..i - 4].copy_from_slice(&1024u32.to_be_bytes());
        x[i..i + 10].copy_from_slice(&[255, 216, 255, 219, 0, 2, 255, 218, 0, 2]);
        x[i + 1022..i + 1024].copy_from_slice(&[255, 217]);
    }
    for step in [100, 1024, 32768] {
        let mut m = Map::default();
        m.parts = (0..x.len())
            .step_by(step)
            .map(|p| plain(p, (p + step).min(x.len())))
            .collect();
        assert_eq!(split(&mut m, &x).len(), 8);
        let mut pos = 0;
        for p in m.parts {
            assert_eq!(p.start, pos);
            assert!(p.end > pos);
            pos = p.end
        }
        assert_eq!(pos, x.len());
    }
}
#[test]
fn malformed_packet_preserves_partition() {
    for size in [0u32, 1024, u32::MAX] {
        let mut x = vec![0; 1032];
        x[..4].copy_from_slice(&size.to_be_bytes());
        x[8..14].copy_from_slice(&[255, 216, 255, 219, 255, 255]);
        x[1030..].copy_from_slice(&[255, 217]);
        let mut m = Map::default();
        m.parts.push(plain(0, x.len()));
        assert!(split(&mut m, &x).is_empty());
        assert_eq!(m.parts.len(), 1);
        assert_eq!(m.parts[0].end, x.len());
    }
}
