//! Validate a complete restore against the still-open original without
//! creating a second uncompressed image. Never commit partial output.
use crate::{
    archive,
    collection::{self, Index},
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read, Seek, Write},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Check<'a> {
    source: Option<&'a mut File>,
    h: Sha256,
    offset: u64,
    buf: Vec<u8>,
}
impl Write for Check<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if let Some(f) = &mut self.source {
            for piece in bytes.chunks(self.buf.len()) {
                let dst = &mut self.buf[..piece.len()];
                f.read_exact(dst)?;
                if piece != dst {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("source mismatch around {}", self.offset),
                    ));
                }
            }
        }
        self.h.update(bytes);
        self.offset += bytes.len() as u64;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
fn check<'a>(source: Option<&'a mut File>) -> Result<Check<'a>> {
    let mut c = Check {
        source,
        h: Sha256::new(),
        offset: 0,
        buf: vec![0; 262144],
    };
    if let Some(f) = &mut c.source {
        f.rewind()?;
    }
    Ok(c)
}
impl Check<'_> {
    fn finish(mut self, id: usize) -> Result<()> {
        if let Some(f) = &mut self.source {
            if f.read(&mut [0u8])? != 0 {
                return Err("source is longer".into());
            }
        }
        println!(
            "image {id} {} bytes SHA256 {:x}",
            self.offset,
            self.h.finalize()
        );
        Ok(())
    }
}
pub(crate) fn compare(f: &mut File, originals: &mut [File], t: usize) -> Result<()> {
    f.sync_all()?;
    f.rewind()?;
    if collection::detect(f)? {
        let ix = Index::load(f)?;
        if ix.files.len() != originals.len() {
            return Err("source file count changed".into());
        }
        for (id, original) in originals.iter_mut().enumerate() {
            let mut out = check(Some(original))?;
            ix.restore(f, &mut out, id, None, t)?;
            out.finish(id)?;
        }
    } else {
        let mut out = check(Some(&mut originals[0]))?;
        archive::unpack(f, &mut out, None, t)?;
        out.finish(0)?;
    }
    Ok(())
}
pub fn digest(f: &mut File) -> Result<String> {
    f.rewind()?;
    let mut h = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    f.rewind()?;
    Ok(format!("{:x}", h.finalize()))
}
pub fn verify(path: &str, expected: Option<&str>) -> Result<()> {
    verify_file(&mut File::open(path)?, expected).map(|_| ())
}
pub(crate) fn verify_file(mut f: &mut File, expected: Option<&str>) -> Result<String> {
    let hash = digest(&mut f)?;
    if let Some(s) = expected {
        if !hash.eq_ignore_ascii_case(s) {
            return Err("archive SHA256 differs".into());
        }
    }
    let t = crate::default_threads();
    if collection::detect(&mut f)? {
        let ix = Index::load(&mut f)?;
        let done = crate::solid::visit(&ix, f, t, &|_, _| Ok(()))?;
        if !done.is_empty() {
            println!("{} library games verified", done.len());
        }
        for id in (0..ix.files.len()).filter(|id| !done.contains(id)) {
            let mut out = check(None)?;
            ix.restore(&mut f, &mut out, id, None, t)?;
            out.finish(id)?;
        }
    } else {
        let mut out = check(None)?;
        archive::unpack(&mut f, &mut out, None, t)?;
        out.finish(0)?;
    }
    println!("verified archive SHA256 {hash}");
    Ok(hash)
}

// Check the actual temporary output before making it visible under its final name.
pub(crate) struct CheckedOutput<'a> {
    f: &'a mut File,
    hash: Sha256,
}
impl<'a> CheckedOutput<'a> {
    pub(crate) fn new(f: &'a mut File) -> Self {
        Self {
            f,
            hash: Sha256::new(),
        }
    }
    pub(crate) fn finish(self) -> Result<()> {
        self.f.sync_all()?;
        let expected = format!("{:x}", self.hash.finalize());
        if digest(self.f)? != expected {
            return Err("output readback failed".into());
        }
        println!("output SHA256 {expected}");
        Ok(())
    }
}
impl Write for CheckedOutput<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.f.write(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.f.flush()
    }
}

#[test]
fn rejects_output_mutation() {
    let mut f = tempfile::tempfile().unwrap();
    let mut out = CheckedOutput::new(&mut f);
    out.write_all(b"unchanged").unwrap();
    out.f.rewind().unwrap();
    out.f.write_all(b"x").unwrap();
    assert!(out.finish().is_err());
}
#[test]
fn rejects_source_mismatch() {
    let mut f = tempfile::tempfile().unwrap();
    f.write_all(b"source").unwrap();
    assert!(check(Some(&mut f)).unwrap().write_all(b"sourcX").is_err());
}
