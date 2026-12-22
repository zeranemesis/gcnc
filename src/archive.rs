//! Indexed envelope. All lengths are little-endian. SHA-256 covers the
//! directory and each packed and unpacked frame separately.
use crate::format;
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom, Write};
use std::{fs::File, path::Path, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MAGIC: &[u8; 4] = b"GCI9";
const ENTRY: usize = 80;
const MAX_FRAMES: u64 = 1 << 20;
const MIB: u64 = 1 << 20;

fn num(x: &[u8]) -> u64 {
    u64::from_le_bytes(x[..8].try_into().unwrap())
}
fn hash(x: &[u8]) -> [u8; 32] {
    Sha256::digest(x).into()
}
// Batch independent small frames to avoid creating a worker pool per frame.
fn batch_width(span: u64, threads: usize) -> usize {
    if span <= MIB {
        (threads * 3).min(32)
    } else {
        1
    }
}
fn pack(
    src: &mut File,
    dst: &mut File,
    span: u64,
    chunk: usize,
    threads: usize,
    fast: bool,
) -> Result<()> {
    let len = src.metadata()?.len();
    let count = len.div_ceil(span);
    if count > MAX_FRAMES {
        return Err("too many frames".into());
    }
    let mut dir = MAGIC.to_vec();
    dir.extend(len.to_le_bytes());
    dir.extend(span.to_le_bytes());
    dst.seek(SeekFrom::Start(52 + count * ENTRY as u64))?;
    let mut ctr = false;
    let mut modes = [0usize; 5];
    let mut filters = 0;
    let width = batch_width(span, threads);
    for first in (0..count).step_by(width) {
        let mut batch = Vec::new();
        for i in first..count.min(first + width as u64) {
            let n = (len - i * span).min(span);
            let mut raw = vec![0; usize::try_from(n)?];
            src.read_exact(&mut raw)?;
            if i == 0 {
                ctr = format::is_ctr(&raw);
            }
            batch.push(raw);
        }
        let inner = if batch.len() == 1 { threads } else { 1 };
        let frames = format::parallel_map(batch.len(), threads, |i| {
            format::compress_frame(&batch[i], chunk, inner, ctr, fast)
        });
        for (raw, (packed, stats)) in batch.into_iter().zip(frames) {
            for (sum, c) in modes.iter_mut().zip(stats.profiles) {
                *sum += c;
            }
            filters += stats.ctr_chunks;
            // A stored frame is distinguished by equal lengths.
            let data = if packed.len() < raw.len() {
                &packed
            } else {
                &raw
            };
            dir.extend(dst.stream_position()?.to_le_bytes());
            dir.extend((data.len() as u64).to_le_bytes());
            dir.extend(hash(data));
            dir.extend(hash(&raw));
            dst.write_all(data)?;
        }
    }
    if src.read(&mut [0u8])? != 0 {
        return Err("input grew while reading".into());
    }
    dst.rewind()?;
    dst.write_all(&dir)?;
    dst.write_all(&hash(&dir))?;
    println!(
        "frames {count}, MLP / linear / pooled / ARM / fast {modes:?}, CTR transforms {filters}"
    );
    Ok(())
}

pub(crate) fn unpack(
    src: &mut File,
    dst: &mut impl Write,
    range: Option<(u64, u64)>,
    threads: usize,
) -> Result<()> {
    let mut dir = vec![0; 20];
    src.read_exact(&mut dir)?;
    if &dir[..4] == format::MAGIC {
        if range.is_some() {
            return Err("range reads require GCI9".into());
        }
        src.read_to_end(&mut dir)?;
        dst.write_all(&format::decompress_bytes(&dir, threads)?)?;
        return Ok(());
    }
    if &dir[..4] != MAGIC {
        return Err("unknown file format".into());
    }
    let len = num(&dir[4..]);
    let span = num(&dir[12..]);
    if span == 0 || span > 4096 * MIB || len.div_ceil(span) > MAX_FRAMES {
        return Err("invalid frame geometry".into());
    }
    let count = len.div_ceil(span) as usize;
    dir.resize(20 + count * ENTRY, 0);
    src.read_exact(&mut dir[20..])?;
    let mut digest = [0; 32];
    src.read_exact(&mut digest)?;
    if hash(&dir) != digest {
        return Err("directory checksum mismatch".into());
    }
    let (start, size) = range.unwrap_or((0, len));
    if start > len || size > len - start {
        return Err("range outside image".into());
    }
    let end = start + size;
    let mut offset = src.stream_position()?;
    let mut selected = Vec::new();
    for (i, e) in dir[20..].chunks_exact(ENTRY).enumerate() {
        let base = i as u64 * span;
        let n = span.min(len - base);
        let size = num(&e[8..]);
        if num(e) != offset || size == 0 || size > n {
            return Err("invalid directory entry".into());
        }
        offset += size;
        if base >= end || base + n <= start || start == end {
            continue;
        }
        selected.push((i, base, n, e));
    }
    for batch in selected.chunks(batch_width(span, threads)) {
        let mut input = Vec::new();
        for &(_, _, _, e) in batch {
            src.seek(SeekFrom::Start(num(e)))?;
            let mut data = vec![0; usize::try_from(num(&e[8..]))?];
            src.read_exact(&mut data)?;
            input.push(data);
        }
        let inner = if batch.len() <= 2 {
            threads / batch.len()
        } else {
            1
        };
        let frames = format::parallel_map(
            batch.len(),
            threads,
            |k| -> std::result::Result<Vec<u8>, String> {
                let (i, _, n, e) = batch[k];
                let data = &input[k];
                if hash(data) != e[16..48] {
                    return Err(format!("packed frame {i} damaged"));
                }
                let raw = if data.len() as u64 == n {
                    data.clone()
                } else {
                    if data.len() < 32 || num(&data[8..]) != n {
                        return Err("invalid frame size".into());
                    }
                    format::decompress_bytes(data, inner.max(1))?
                };
                if raw.len() as u64 != n || hash(&raw) != e[48..80] {
                    return Err(format!("restored frame {i} damaged"));
                }
                Ok(raw)
            },
        );
        for (&(_, base, n, _), result) in batch.iter().zip(frames) {
            let raw = result?;
            dst.write_all(&raw[start.saturating_sub(base) as usize..(end - base).min(n) as usize])?;
        }
    }
    if offset != src.metadata()?.len() {
        return Err("archive length mismatch".into());
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    let t = Instant::now();
    if args.len() < 4 {
        return Err("missing input or output".into());
    }
    let mut src = File::open(&args[2])?;
    let output = Path::new(&args[3]);
    if output.try_exists()? {
        return Err("output already exists".into());
    }
    let mut dst = tempfile::NamedTempFile::new_in(crate::temp_dir_for(output))?;
    let arg = |i: usize, d: u64| -> Result<u64> {
        Ok(args.get(i).map(|s| s.parse()).transpose()?.unwrap_or(d))
    };
    let cmd = &args[1];
    let threads = arg(
        match cmd.as_str() {
            "read" => 6,
            "extract" => 5,
            "compress" | "play" => 5,
            _ => 4,
        },
        super::default_threads() as u64,
    )?;
    if !(1..=256).contains(&threads) {
        return Err("threads must be 1..256".into());
    }
    let before = src.metadata()?.len();
    if cmd == "compress" || cmd == "play" {
        let kb = arg(4, if cmd == "play" { 32 } else { 256 })?;
        let mb = arg(6, 0)?;
        if !(4..=4096).contains(&kb) || mb > 4096 {
            return Err("chunk 4..4096 KiB; frame 0..4096 MiB".into());
        }
        let span = if cmd == "play" && mb == 0 {
            MIB / 2
        } else if mb == 0 {
            if before <= 1536 * MIB {
                before.max(1)
            } else {
                32 * MIB
            }
        } else {
            mb * MIB
        };
        pack(
            &mut src,
            dst.as_file_mut(),
            span,
            kb as usize * 1024,
            threads as usize,
            cmd == "play",
        )?;
    } else {
        let range = if cmd == "read" {
            if args.len() < 6 {
                return Err("missing byte offset and length".into());
            }
            Some((arg(4, 0)?, arg(5, 0)?))
        } else {
            None
        };
        let id = match cmd.as_str() {
            "extract" => Some(args.get(4).ok_or("missing game number")?.parse::<usize>()?),
            "read" => args.get(7).map(|s| s.parse::<usize>()).transpose()?,
            _ => None,
        };
        let mut checked = crate::integrity::CheckedOutput::new(dst.as_file_mut());
        if crate::collection::detect(&mut src)? {
            crate::collection::restore(&mut src, &mut checked, id, range, threads as usize)?;
        } else if id.is_some() {
            return Err("expected library".into());
        } else {
            unpack(&mut src, &mut checked, range, threads as usize)?;
        }
        checked.finish()?;
    }
    dst.as_file().sync_all()?;
    if cmd == "compress" || cmd == "play" {
        crate::integrity::compare(
            dst.as_file_mut(),
            std::slice::from_mut(&mut src),
            threads as usize,
        )?;
        println!(
            "archive SHA256 {}",
            crate::integrity::digest(dst.as_file_mut())?
        );
    }
    let after = dst.as_file().metadata()?.len();
    dst.persist_noclobber(output)?;
    println!(
        "{cmd} {before} -> {after} bytes in {:.3}s",
        t.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    fn make(data: &[u8], threads: usize, fast: bool) -> Vec<u8> {
        let mut src = tempfile::tempfile().unwrap();
        src.write_all(data).unwrap();
        src.rewind().unwrap();
        let mut dst = tempfile::tempfile().unwrap();
        pack(&mut src, &mut dst, 65536, 32768, threads, fast).unwrap();
        dst.rewind().unwrap();
        let mut buf = Vec::new();
        dst.read_to_end(&mut buf).unwrap();
        buf
    }
    fn restore(data: &[u8], range: Option<(u64, u64)>) -> Result<Vec<u8>> {
        let mut src = tempfile::tempfile()?;
        src.write_all(data)?;
        src.rewind()?;
        let mut dst = tempfile::tempfile()?;
        unpack(&mut src, &mut dst, range, 2)?;
        dst.rewind()?;
        let mut v = vec![];
        dst.read_to_end(&mut v)?;
        Ok(v)
    }
    #[test]
    fn ranges_and_threads() {
        let mut x: Vec<_> = (0..135173u32)
            .map(|i| (i.wrapping_mul(13) >> 5) as u8)
            .collect();
        x[256..260].copy_from_slice(b"NCSD");
        for fast in [true, false] {
            let a = make(&x, 1, fast);
            assert_eq!(a, make(&x, 4, fast));
            assert_eq!(restore(&a, None).unwrap(), x);
            assert_eq!(restore(&a, Some((65529, 65550))).unwrap(), x[65529..131079]);
            assert!(restore(&a, Some((u64::MAX, 1))).is_err());
            assert!(restore(&a, Some((135173, 1))).is_err());
            assert_eq!(restore(&a, Some((135173, 0))).unwrap().len(), 0);
        }
    }
    #[test]
    fn damaged_frames_are_isolated() {
        let x = vec![42; 80000];
        let mut a = make(&x, 1, false);
        assert!(restore(&a[..a.len() - 1], None).is_err());
        a[25] ^= 1;
        assert!(restore(&a, None).is_err());
        a[25] ^= 1;
        *a.last_mut().unwrap() ^= 1;
        assert!(restore(&a, None).is_err());
        assert_eq!(restore(&a, Some((15, 1))).unwrap(), [42]);
    }
    #[test]
    fn empty_and_stored() {
        for x in [&b""[..], b"xyz"] {
            assert_eq!(restore(&make(x, 1, false), None).unwrap(), x);
        }
    }
    #[test]
    fn no_overwrite_or_partial_output() {
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("bad");
        let dst = d.path().join("out");
        fs::write(&src, b"truncated").unwrap();
        let args = vec![
            "gcnc".into(),
            "decompress".into(),
            src.display().to_string(),
            dst.display().to_string(),
        ];
        assert!(run(&args).is_err());
        assert!(!dst.exists());
        fs::write(&dst, b"keep").unwrap();
        assert!(run(&args).is_err());
        assert_eq!(fs::read(dst).unwrap(), b"keep");
    }
}
