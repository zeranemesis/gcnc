//! Sound streams whose header says how to decode them: Nintendo DSP-ADPCM in `CSTM`, `CWAV` (3DS), `FSTM`,
//! `FWAV` (Wii U, Switch), `RSTM` (Wii, GameCube) and `.dsp`, IMA-ADPCM in `SWAR`, `SWAV` and `STRM` (DS).
//! The engine then follows the exact decoder, and hears one channel while it predicts the other.
use std::ops::Range;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Frames of 8 bytes, with the prediction table of each channel.
    Dsp(Vec<[i16; 16]>),
    /// Four bytes of state in front of each `step`, then one nibble per sample.
    Ima { channels: u8 },
    /// Super Nintendo samples: frames of 9 bytes, a header then 16 nibbles.
    Brr,
}

/// Part of a stream: `channels` in turn, `step` bytes each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Track {
    /// Place of the part in its block or image.
    pub at: u64,
    pub len: u64,
    /// Bytes between the start of a turn of all channels and `at`.
    pub phase: u32,
    pub step: u32,
    pub kind: Kind,
}

/// Stands for the number of channels of `Kind::Brr` in a block.
const BRR: u8 = 31;
pub const MAX_CHANNELS: usize = 8;
const MAX_STEP: u32 = 1 << 21;
pub const MAX_TRACKS: usize = 4096;

impl Track {
    pub fn channels(&self) -> usize {
        match &self.kind {
            Kind::Dsp(tables) => tables.len(),
            Kind::Ima { channels } => (*channels).into(),
            Kind::Brr => 1,
        }
    }
    /// Bytes of a turn of all channels.
    pub fn cycle(&self) -> u64 {
        u64::from(self.step) * self.channels() as u64
    }
    fn valid(&self) -> bool {
        (1..=MAX_CHANNELS).contains(&self.channels())
            && self.step >= 8
            && self.step <= MAX_STEP
            && (self.step % 8 == 0 || !matches!(self.kind, Kind::Dsp(_)))
            && u64::from(self.phase) < self.cycle()
            && self.len > 0
    }
}

/// Parts of the tracks inside `range`, relative to its start.
pub fn clip(all: &[Track], range: Range<u64>) -> Vec<Track> {
    let first = all.partition_point(|t| t.at + t.len <= range.start);
    let mut out = Vec::new();
    for t in &all[first..] {
        if t.at >= range.end || out.len() == MAX_TRACKS {
            break;
        }
        let from = t.at.max(range.start);
        let to = (t.at + t.len).min(range.end);
        if to - from < 64 {
            continue;
        }
        let phase = (u64::from(t.phase) + from - t.at) % t.cycle();
        out.push(Track { at: from - range.start, len: to - from, phase: phase as u32, ..t.clone() });
    }
    out
}

fn number(out: &mut Vec<u8>, mut v: u64) {
    while v > 127 {
        out.push(v as u8 | 128);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Compact form in front of a coded block.
pub fn write(tracks: &[Track]) -> Vec<u8> {
    let mut out = Vec::new();
    number(&mut out, tracks.len() as u64);
    let (mut end, mut before) = (0, None);
    for t in tracks {
        // The parts of a stream share their tables. A single turn needs no length.
        let same = before == Some(&t.kind);
        let once = t.channels() == 1 && t.phase == 0 && u64::from(t.step) == t.len;
        let ima = !matches!(t.kind, Kind::Dsp(_));
        let channels = if t.kind == Kind::Brr { BRR } else { t.channels() as u8 };
        out.push(channels | u8::from(ima) << 5 | u8::from(once) << 6 | u8::from(same) << 7);
        number(&mut out, t.at - end);
        number(&mut out, t.len);
        if !once {
            number(&mut out, t.step.into());
            number(&mut out, t.phase.into());
        }
        if let (Kind::Dsp(tables), false) = (&t.kind, same) {
            out.extend(tables.iter().flatten().flat_map(|v| v.to_le_bytes()));
        }
        end = t.at + t.len;
        before = Some(&t.kind);
    }
    out
}

/// Read what `write` made for a block of `n` bytes; also returns its size.
pub fn read(x: &[u8], n: usize) -> Option<(Vec<Track>, usize)> {
    let mut rest = x;
    fn take<'a>(x: &mut &'a [u8], k: usize) -> Option<&'a [u8]> {
        let (a, b) = x.split_at_checked(k)?;
        *x = b;
        Some(a)
    }
    fn number(x: &mut &[u8]) -> Option<u32> {
        let mut v = 0u64;
        for i in 0..5 {
            let b = take(x, 1)?[0];
            v |= u64::from(b & 127) << (7 * i);
            if b < 128 {
                return v.try_into().ok();
            }
        }
        None
    }
    let count = number(&mut rest)? as usize;
    if count > MAX_TRACKS {
        return None;
    }
    let mut out: Vec<Track> = Vec::new();
    let mut end = 0u64;
    for _ in 0..count {
        let head = take(&mut rest, 1)?[0];
        let at = end + u64::from(number(&mut rest)?);
        let len = number(&mut rest)?;
        let (step, phase) = if head & 64 != 0 { (len, 0) } else { (number(&mut rest)?, number(&mut rest)?) };
        let channels = head & 31;
        let kind = if head & 63 == 32 | BRR {
            Kind::Brr
        } else if head & 32 != 0 {
            Kind::Ima { channels }
        } else if head & 128 != 0 {
            out.last()?.kind.clone()
        } else {
            let raw = take(&mut rest, usize::from(channels) * 32)?;
            let table = |c: &[u8]| std::array::from_fn(|i| i16::from_le_bytes([c[2 * i], c[2 * i + 1]]));
            Kind::Dsp(raw.chunks(32).map(table).collect())
        };
        let t = Track { at, len: len.into(), step, phase, kind };
        if (t.kind != Kind::Brr && t.channels() != usize::from(channels)) || !t.valid() || t.at + t.len > n as u64 {
            return None;
        }
        end = t.at + t.len;
        out.push(t);
    }
    Some((out, x.len() - rest.len()))
}

/// Frames of the shortest sample worth following, and of the longest one that fits in the sound memory.
const MIN_BRR: usize = 16;
const MAX_BRR: usize = 65536 / 9;

/// Super Nintendo samples have no other mark than their frames: a scale of 12 at most, and one bit at the end.
pub fn find_brr(x: &[u8]) -> Vec<Track> {
    let mut out = Vec::new();
    let mut p = 0;
    while p + 9 * MIN_BRR <= x.len() && out.len() < MAX_TRACKS {
        let Some(n) = brr_frames(&x[p..]) else {
            p += 1;
            continue;
        };
        out.push(Track { at: p as u64, len: 9 * n as u64, phase: 0, step: 9 * n as u32, kind: Kind::Brr });
        p += 9 * n;
    }
    out
}

/// Frames of the sample at the start of `x`, if it looks like one.
fn brr_frames(x: &[u8]) -> Option<usize> {
    let (mut busy, mut jumps, mut last) = (0, 0, *x.first()?);
    for (i, f) in x.chunks_exact(9).take(MAX_BRR).enumerate() {
        let (head, end) = (f[0], f[0] & 1 != 0);
        // The loop bit does not change inside a sample.
        if head > 0xCF || (!end && (head ^ last) & 2 != 0) {
            return None;
        }
        busy += usize::from(head >= 0x20 && f[2..].iter().filter(|&&b| b != f[1]).count() >= 5);
        jumps += usize::from((head >> 4).abs_diff(last >> 4));
        last = head;
        // Nor does it stay flat, and the scale changes slowly. Testing early keeps long empty areas quick.
        let n = i + 1;
        let fine = busy * 2 > n && jumps <= n * 2;
        if end {
            return (n >= MIN_BRR && fine).then_some(n);
        }
        if n % (2 * MIN_BRR) == 0 && busy * 4 < n {
            return None;
        }
    }
    None
}

/// Bounds-checked reads in either byte order.
struct View<'a> {
    x: &'a [u8],
    big: bool,
}
impl View<'_> {
    fn u16(&self, at: usize) -> Option<u16> {
        let b = self.x.get(at..at.checked_add(2)?)?.try_into().ok()?;
        Some(if self.big { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
    }
    fn u32(&self, at: usize) -> Option<usize> {
        let b = self.x.get(at..at.checked_add(4)?)?.try_into().ok()?;
        Some(if self.big { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) } as usize)
    }
    fn table(&self, at: usize) -> Option<[i16; 16]> {
        let mut t = [0; 16];
        for (i, v) in t.iter_mut().enumerate() {
            *v = self.u16(at + 2 * i)? as i16;
        }
        Some(t)
    }
    /// Interleaved streams. `info` gives the fields after the codec, `data` the first sample.
    fn stream(&self, info: usize, sizes: usize, data: usize, tables: Vec<[i16; 16]>, at: u64) -> Option<Vec<Track>> {
        if *self.x.get(info)? != 2 {
            return None;
        }
        let blocks = self.u32(sizes)? as u64;
        let step = self.u32(sizes + 4)? as u32;
        let (last, padded) = (self.u32(sizes + 12)? as u64, self.u32(sizes + 20)? as u32);
        let n = tables.len() as u64;
        let start = at + data as u64;
        let whole = blocks.checked_sub(1)?.checked_mul(u64::from(step))?.checked_mul(n)?;
        if last > u64::from(padded) || whole > 1 << 32 {
            return None;
        }
        let body = Track { at: start, len: whole, phase: 0, step, kind: Kind::Dsp(tables.clone()) };
        let tail = Track { at: start + whole, len: u64::from(padded) * n, phase: 0, step: padded, kind: Kind::Dsp(tables) };
        Some([body, tail].into_iter().filter(Track::valid).collect())
    }
    /// `CSTM` and `FSTM`.
    fn cstm(&self, at: u64) -> Option<Vec<Track>> {
        let (mut info, mut data) = (0, 0);
        for i in 0..usize::from(self.u16(16)?).min(8) {
            match self.u16(20 + 12 * i)? {
                0x4000 => info = self.u32(24 + 12 * i)?,
                0x4002 => data = self.u32(24 + 12 * i)?,
                _ => {}
            }
        }
        if info == 0 || data == 0 {
            return None;
        }
        let base = info + 8;
        let head = base + self.u32(base + 4)?;
        let list = base + self.u32(base + 20)?;
        let count = self.u32(list)?;
        if !(1..=MAX_CHANNELS).contains(&count) || usize::from(*self.x.get(head + 2)?) != count {
            return None;
        }
        let tables = (0..count)
            .map(|c| {
                let channel = list + self.u32(list + 8 + 8 * c)?;
                self.table(channel + self.u32(channel + 4)?)
            })
            .collect::<Option<Vec<_>>>()?;
        let first = data + 8 + self.u32(head + 0x34)?;
        self.stream(head, head + 16, first, tables, at)
    }
    fn rstm(&self, at: u64) -> Option<Vec<Track>> {
        let base = self.u32(16)? + 8;
        let head = base + self.u32(base + 4)?;
        let list = base + self.u32(base + 20)?;
        let count = usize::from(*self.x.get(list)?);
        if !(1..=MAX_CHANNELS).contains(&count) || usize::from(*self.x.get(head + 2)?) != count {
            return None;
        }
        let tables = (0..count)
            .map(|c| {
                let channel = base + self.u32(list + 8 + 8 * c)?;
                self.table(base + self.u32(channel + 4)?)
            })
            .collect::<Option<Vec<_>>>()?;
        self.stream(head, head + 20, self.u32(head + 16)?, tables, at)
    }
    /// `CWAV` and `FWAV`: the channels lie one after the other.
    fn cwav(&self, at: u64) -> Option<Vec<Track>> {
        let (mut info, mut data) = (0, 0);
        for i in 0..usize::from(self.u16(16)?).min(8) {
            match self.u16(20 + 12 * i)? {
                0x7000 => info = self.u32(24 + 12 * i)?,
                0x7001 => data = self.u32(24 + 12 * i)?,
                _ => {}
            }
        }
        if info == 0 || data == 0 || *self.x.get(info + 8)? != 2 {
            return None;
        }
        let size = self.u32(info + 20)?.div_ceil(14) * 8;
        let list = info + 28;
        let count = self.u32(list)?;
        if !(1..=2).contains(&count) || size == 0 || size > 1 << 26 {
            return None;
        }
        let mut first = [0; 2];
        let mut tables = Vec::new();
        for c in 0..count {
            let channel = list + self.u32(list + 8 + 8 * c)?;
            first[c] = data + 8 + self.u32(channel + 4)?;
            tables.push(self.table(channel + self.u32(channel + 12)?)?);
        }
        Some(self.apart(&first[..count], size, tables, at))
    }
    /// Channels in separate areas of `size` bytes.
    fn apart(&self, first: &[usize], size: usize, tables: Vec<[i16; 16]>, at: u64) -> Vec<Track> {
        let track = |first: usize, len: usize, step: usize, tables: Vec<[i16; 16]>| Track {
            at: at + first as u64,
            len: len as u64,
            phase: 0,
            step: u32::try_from(step.next_multiple_of(8)).unwrap_or(0),
            kind: Kind::Dsp(tables),
        };
        if let [a, b] = *first {
            if b >= a + size && b - a <= size + 64 && (b - a) % 8 == 0 && b - a <= MAX_STEP as usize {
                return vec![track(a, b - a + size, b - a, tables)];
            }
        }
        // Too long for one turn: `step` only matters with several channels.
        let mut out: Vec<Track> = first
            .iter()
            .zip(tables)
            .map(|(&a, t)| track(a, size, size.next_multiple_of(8).min(MAX_STEP as usize), vec![t]))
            .collect();
        out.sort_by_key(|t| t.at);
        out
    }
    /// One DS sample: 12 bytes of description, then the sound.
    fn sample(&self, info: usize, at: u64) -> Option<Track> {
        let size = (usize::from(self.u16(info + 6)?) + self.u32(info + 8)?).checked_mul(4)?;
        if self.x.get(info)? != &2 || !(64..=MAX_STEP as usize).contains(&size) || self.u16(info + 14)? > 88 {
            return None;
        }
        let at = at + info as u64 + 12;
        Some(Track { at, len: size as u64, phase: 0, step: size as u32, kind: Kind::Ima { channels: 1 } })
    }
    fn swar(&self, at: u64) -> Option<Vec<Track>> {
        let count = self.u32(56)?;
        if self.x.get(16..20)? != b"DATA" || count > 1 << 14 {
            return None;
        }
        let mut all: Vec<Track> =
            (0..count).map_while(|i| self.u32(60 + 4 * i)).filter_map(|o| self.sample(o, at)).collect();
        all.sort_by_key(|t| t.at);
        Some(all)
    }
    fn strm(&self, at: u64) -> Option<Vec<Track>> {
        let head = self.x.get(..64)?;
        let channels = head[26];
        if &head[16..20] != b"HEAD" || head[24] != 2 || !(1..=2).contains(&channels) {
            return None;
        }
        let (data, blocks, step, last) = (self.u32(40)?, self.u32(44)?, self.u32(48)?, self.u32(56)?);
        let whole = (blocks.checked_sub(1)? as u64).checked_mul(step as u64)? * u64::from(channels);
        if step > MAX_STEP as usize || last > step || whole > 1 << 30 {
            return None;
        }
        let part = |at: u64, len: u64, step: usize| Track {
            at,
            len,
            phase: 0,
            step: step as u32,
            kind: Kind::Ima { channels },
        };
        let at = at + data as u64;
        let parts = [part(at, whole, step), part(at + whole, last as u64 * u64::from(channels), last)];
        Some(parts.into_iter().filter(Track::valid).collect())
    }

    /// `.dsp`: 96 bytes per channel, then the samples of a single channel.
    fn dsp(&self, at: u64) -> Option<Vec<Track>> {
        let (samples, nibbles) = (self.u32(0)?, self.u32(4)?);
        let rate = self.u32(8)?;
        let expected = samples / 14 * 16 + if samples % 14 != 0 { samples % 14 + 2 } else { 0 };
        if !(1400..=1 << 27).contains(&samples)
            || nibbles.abs_diff(expected) > 16
            || !(4000..=48000).contains(&rate)
            || self.u16(12)? > 1
            || self.u16(14)? != 0
            || self.u16(60)? != 0
        {
            return None;
        }
        // Both start with the header of the first frame.
        if usize::from(self.u16(62)?) != usize::from(*self.x.get(96)?) {
            return None;
        }
        Some(self.apart(&[96], nibbles.div_ceil(16) * 8, vec![self.table(28)?], at))
    }
}

/// Find the streams of `x`, which lies at `base` in its image. The tracks may go on after `x`.
pub fn find(x: &[u8], base: u64) -> Vec<Track> {
    let mut out: Vec<Track> = Vec::new();
    for at in (0..x.len().saturating_sub(128)).step_by(4) {
        let head = &x[at..];
        let view = |big: bool| View { x: head, big };
        // Little-endian files start their byte order mark with FF.
        let big = head[4] == 0xFE;
        let found = match &head[..4] {
            b"CSTM" | b"FSTM" => view(big).cstm(base + at as u64),
            b"CWAV" | b"FWAV" => view(big).cwav(base + at as u64),
            b"SWAR" => view(false).swar(base + at as u64),
            b"SWAV" => view(false).sample(24, base + at as u64).map(|t| vec![t]),
            b"STRM" => view(false).strm(base + at as u64),
            b"RSTM" => view(true).rstm(base + at as u64),
            // Cheap test first: the counts of samples and nibbles are close and small.
            [0, a, b, _] if head[4] == 0 && u16::from_be_bytes([*a, *b]) >= 5 && head[14] | head[15] == 0 => {
                view(true).dsp(base + at as u64)
            }
            _ => continue,
        };
        out.extend(found.unwrap_or_default());
    }
    out.sort_by_key(|t| t.at);
    separate(out)
}

/// Drop what overlaps the track before.
pub fn separate(mut all: Vec<Track>) -> Vec<Track> {
    let mut end = 0;
    all.retain(|t| {
        let keep = t.at >= end && t.valid();
        if keep {
            end = t.at + t.len;
        }
        keep
    });
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(at: u64, len: u64, step: u32, channels: usize) -> Track {
        let tables = (0..channels).map(|c| std::array::from_fn(|i| (i * 100 + c) as i16 - 700)).collect();
        Track { at, len, phase: 0, step, kind: Kind::Dsp(tables) }
    }

    #[test]
    fn parts_and_their_notes() {
        let mut all = [track(100, 1000, 64, 2), track(1100, 90, 32, 2), track(5000, 4000, 4000, 1)];
        all[1].kind = Kind::Ima { channels: 2 };
        let got = clip(&all, 500..6000);
        assert_eq!(got.len(), 3);
        assert_eq!((got[0].at, got[0].len, got[0].phase), (0, 600, 400 % 128));
        assert_eq!((got[2].at, got[2].len, got[2].phase), (4500, 1000, 0));
        assert_eq!(clip(&all, 5500..5600)[0].phase, 500);
        let w = write(&got);
        assert_eq!(read(&w, 5500).unwrap(), (got, w.len()));
        assert!(read(&w, 5499).is_none(), "outside the block");
        for cut in 0..w.len() {
            assert!(read(&w[..cut], 5500).is_none());
        }
        for i in 0..w.len() {
            let mut bad = w.clone();
            bad[i] ^= 0xFF;
            let _ = read(&bad, 5500);
        }
    }

    #[test]
    fn empty_areas_are_searched_quickly() {
        let start = std::time::Instant::now();
        for b in [0u8, 0x20, 0xFF] {
            assert!(find_brr(&vec![b; 8 << 20]).is_empty());
        }
        assert!(start.elapsed().as_secs() < 20);
    }

    #[test]
    fn junk_headers_are_harmless() {
        let mut x = vec![0u8; 4096];
        let mut s = 1u32;
        for round in 0..2000 {
            for b in x.iter_mut().step_by(1 + round % 7) {
                s = s.wrapping_mul(0x0019_660D).wrapping_add(0x3C6E_F35F);
                *b = if s >> 30 == 0 { (s >> 16) as u8 } else { (s >> 28) as u8 };
            }
            for (i, m) in [b"CSTM", b"CWAV", b"RSTM", b"SWAR", b"STRM"].iter().enumerate() {
                x[i * 700..i * 700 + 4].copy_from_slice(*m);
                x[i * 700 + 4] = if round & 1 == 0 { 0xFE } else { 0xFF };
            }
            for t in find(&x, 0) {
                assert!(t.valid());
            }
        }
    }
}
