//! Neurons that follow the decoder of ADPCM streams found by their headers (see `tracks`).
//!
//! Three linear neurons in a row predict the next sample, each one what the ones before missed: a long
//! one on the sound itself (its changes for IMA), one on both channels around the same instant, and a short one. 32-bit
//! integers only, so that every machine finds the same values.
use crate::tracks::{Kind, Track, MAX_CHANNELS};

const LONG: usize = 256;
const OWN: usize = 32;
const SIDE: usize = 16;
const SHORT: usize = 16;
/// Samples before the first one, all zero.
const PAD: usize = LONG;

#[inline(always)]
fn guess<const T: usize>(w: &[i32; T], x: &[i16; T]) -> i32 {
    let mut s = 0i32;
    for i in 0..T {
        s = s.wrapping_add((w[i] >> 11).wrapping_mul(i32::from(x[i])) >> 7);
    }
    (s >> 6).clamp(-65536, 65536)
}

/// Normalized step toward `err`, which stands for `rate / 1024` of it.
#[inline(always)]
fn learn<const T: usize>(w: &mut [i32; T], x: &[i16; T], power: i64, err: i32, rate: i64) {
    // `rate * err / power`, as a 15-bit mantissa and a shift. Weights have 24 bits after the point: the
    // steps of a long neuron are tiny.
    let g = ((i64::from(err) * rate) << 36) / (power + 64 * T as i64);
    let e = (50 - g.unsigned_abs().leading_zeros() as i32).clamp(0, 22);
    let m = (g >> e).clamp(-32767, 32767) as i32;
    let down = 22 - e;
    let half = 1i32 << down >> 1;
    for i in 0..T {
        w[i] = (w[i] + (m * i32::from(x[i]) + half >> down)).clamp(-(1 << 25), (1 << 25) - 1);
    }
}

#[inline(always)]
fn power<const T: usize>(x: &[i16; T]) -> i64 {
    // Rounded down by up to 128 per sample, which does not matter here.
    i64::from(x.iter().fold(0i32, |s, &v| s.wrapping_add(i32::from(v) * i32::from(v) >> 7))) << 7
}

struct Channel {
    table: [i16; 16],
    /// Decoded samples, and what the long neuron missed, in order of time.
    out: Vec<i16>,
    rest: Vec<i16>,
    long: [i32; LONG],
    both: [i32; OWN + SIDE],
    short: [i32; SHORT],
    recent: [i16; SHORT],
    /// Energy of the samples that the long neuron sees.
    power: i64,
    head: u32,
    last: u32,
    before: u32,
    miss: i32,
    /// State of an IMA decoder.
    index: i32,
    value: i32,
}

pub(crate) struct Follow {
    tracks: Vec<Track>,
    /// Current track, and the end of the bytes already heard.
    now: usize,
    heard: usize,
    started: bool,
    sides: Vec<Channel>,
    ima: bool,
    brr: bool,
    count: usize,
    ch: usize,
    /// Byte of the frame and time of the next sample.
    place: usize,
    time: usize,
    inside: u32,
    peak: u32,
    base: i32,
    scale: u32,
    parts: [i32; 3],
    seen: [i16; OWN + SIDE],
    pub(crate) expect: i32,
}

impl Follow {
    pub(crate) fn new(tracks: Vec<Track>) -> Self {
        Self {
            tracks,
            now: 0,
            heard: 0,
            started: false,
            sides: Vec::new(),
            ima: false,
            brr: false,
            count: 0,
            ch: 0,
            place: 0,
            time: PAD,
            inside: 0,
            peak: 0,
            base: 0,
            scale: 0,
            parts: [0; 3],
            seen: [0; OWN + SIDE],
            expect: 0,
        }
    }
    /// Get ready for the byte at `at`; `false` when it is not sound.
    #[inline(always)]
    pub(crate) fn seek(&mut self, at: usize) -> bool {
        while self.tracks.get(self.now).is_some_and(|t| (t.at + t.len) as usize <= at) {
            self.now += 1;
            self.started = false;
        }
        let Some(t) = self.tracks.get(self.now).filter(|t| t.at as usize <= at) else {
            return false;
        };
        let from = at - t.at as usize + t.phase as usize;
        let (step, count) = (t.step as usize, t.channels());
        if !self.started {
            self.started = true;
            self.begin();
        }
        let turn = from / (step * count);
        let rest = from % (step * count);
        self.ch = rest / step;
        // Buffers start at the turn of the first byte.
        let first = self.tracks[self.now].phase as usize / (step * count);
        let turn = turn - first;
        if self.ima {
            self.place = rest % step;
            self.time = PAD + (turn * (step - 4) + self.place.saturating_sub(4)) * 2;
        } else {
            let (frame, samples) = if self.brr { (9, 16) } else { (8, 14) };
            self.place = rest % frame;
            self.time = PAD + (turn * step + rest % step) / frame * samples + self.place.saturating_sub(1) * 2;
        }
        true
    }
    #[inline(never)]
    fn begin(&mut self) {
        let t = &self.tracks[self.now];
        self.count = t.channels().min(MAX_CHANNELS);
        self.ima = matches!(t.kind, Kind::Ima { .. });
        self.brr = t.kind == Kind::Brr;
        let turns = (t.phase as usize + t.len as usize).div_ceil(t.cycle() as usize);
        let one = if self.count == 1 { t.phase as usize + t.len as usize } else { turns * t.step as usize };
        let size = PAD + if self.ima || self.brr { one * 2 } else { one.div_ceil(8) * 14 } + SIDE;
        while self.sides.len() < self.count {
            self.sides.push(Channel {
                table: [0; 16],
                out: Vec::new(),
                rest: Vec::new(),
                long: [0; LONG],
                both: [0; OWN + SIDE],
                short: [0; SHORT],
                recent: [0; SHORT],
                power: 0,
                head: 0,
                last: 0,
                before: 0,
                miss: 64,
                index: 0,
                value: 0,
            });
        }
        for (i, c) in self.sides[..self.count].iter_mut().enumerate() {
            if let Kind::Dsp(tables) = &t.kind {
                c.table = tables[i];
            }
            if self.brr {
                c.table[..8].copy_from_slice(&[0, 0, 1920, 0, 3904, -1920, 3680, -1664]);
            }
            for v in [&mut c.out, &mut c.rest] {
                v.clear();
                v.resize(size, 0);
            }
            c.recent = [0; SHORT];
            c.power = 0;
        }
    }
    #[inline(always)]
    pub(crate) fn header(&self) -> bool {
        self.place < if self.ima { 4 } else { 1 }
    }
    /// Whether the first sample of a byte is in its low nibble.
    #[inline(always)]
    pub(crate) fn low_first(&self) -> bool {
        self.ima && self.place >= 4
    }
    #[inline(always)]
    fn decoder(&mut self) {
        let c = &self.sides[self.ch];
        if self.ima {
            self.base = STEPS[c.index as usize];
            self.scale = c.index as u32 >> 2;
            return;
        }
        let i = (c.head >> 4 & 7) as usize * 2;
        let h = [c.out[self.time - 1], c.out[self.time - 2]].map(i32::from);
        let (a, b) = (i32::from(c.table[i]), i32::from(c.table[i + 1]));
        self.base = (a.wrapping_mul(h[0])).wrapping_add(b.wrapping_mul(h[1]));
        self.scale = (c.head & 15).min(12);
    }
    /// Predict the next nibble.
    #[inline(always)]
    pub(crate) fn aim(&mut self) {
        self.decoder();
        let t = self.time;
        let c = &self.sides[self.ch];
        let long = guess(&c.long, c.out[t - LONG..t].try_into().unwrap());
        self.seen[..OWN].copy_from_slice(&c.rest[t - OWN..t]);
        match self.sides[..self.count].get(self.ch ^ 1) {
            Some(o) => self.seen[OWN..].copy_from_slice(&o.rest[t - SIDE / 2..t + SIDE / 2]),
            None => self.seen[OWN..].fill(0),
        }
        let both = guess(&c.both, &self.seen);
        let short = guess(&c.short, &c.recent);
        self.parts = [long, both, short];
        self.expect = self.steps(long + both + short);
    }
    /// Nibble that would give the sample `v`, in quarters of a step.
    #[inline(always)]
    fn steps(&self, v: i32) -> i32 {
        if self.ima {
            return (v * 8 / self.base).clamp(-36, 36);
        }
        ((v - (self.base >> 11)) * 4 >> self.scale).clamp(-36, 36)
    }
    #[inline(always)]
    pub(crate) fn nibble(&mut self, v: u32) {
        let s = self.decode(v);
        let t = self.time;
        let [long, both, short] = self.parts;
        let c = &mut self.sides[self.ch];
        let miss = (s - long - both - short).abs();
        let steps = if self.ima { miss * 16 / self.base } else { miss * 16 >> self.scale };
        c.miss += (steps.min(512) * 4 - c.miss) >> 4;
        let d = s - long;
        learn(&mut c.long, c.out[t - LONG..t].try_into().unwrap(), c.power, d, 12);
        learn(&mut c.both, &self.seen, power(&self.seen), d - both, 32);
        learn(&mut c.short, &c.recent, power(&c.recent), d - both - short, 24);
        c.recent.copy_within(0..SHORT - 1, 1);
        c.recent[0] = (d - both).clamp(-32767, 32767) as i16;
        c.rest[t] = d.clamp(-32767, 32767) as i16;
        self.put(v, s);
    }
    /// Next sample, or its change for IMA.
    #[inline(always)]
    fn decode(&mut self, v: u32) -> i32 {
        if self.ima {
            let c = &mut self.sides[self.ch];
            let m = (v & 7) as i32;
            let size = (self.base * (2 * m + 1)) >> 3;
            let next = (c.value + if v & 8 != 0 { -size } else { size }).clamp(-32767, 32767);
            let change = (next - c.value).clamp(-32767, 32767);
            c.value = next;
            c.index = (c.index + [-1, -1, -1, -1, 2, 4, 6, 8][m as usize]).clamp(0, 88);
            return change;
        }
        let signed = (v as i32 ^ 8) - 8;
        ((signed << (11 + self.scale)).wrapping_add(1024).wrapping_add(self.base) >> 11).clamp(-32768, 32767)
    }
    #[inline(always)]
    fn put(&mut self, v: u32, s: i32) {
        let t = self.time;
        let c = &mut self.sides[self.ch];
        c.out[t] = s as i16;
        let old = i64::from(c.out[t - LONG]);
        c.power += i64::from(s) * i64::from(s) - old * old;
        c.before = c.last;
        c.last = v;
        self.peak = self.peak.max(((v as i32 ^ 8) - 8).unsigned_abs());
        self.time += 1;
        self.inside += 1;
    }
    #[inline(always)]
    pub(crate) fn head(&mut self, b: u8) {
        let c = &mut self.sides[self.ch];
        if self.ima {
            match self.place {
                0 => c.value = b.into(),
                1 => c.value = i32::from(i16::from_le_bytes([c.value as u8, b])),
                2 => c.index = i32::from(b).min(88),
                _ => {}
            }
        }
        // The DSP order: predictor, then scale.
        c.head = if self.brr { u32::from(b >> 4) | u32::from(b & 12) << 2 } else { b.into() };
        self.inside = 0;
        self.peak = 0;
    }
    /// Go through the bytes that repeated earlier ones, up to `at`. The neurons only learn from the end.
    #[inline(always)]
    pub(crate) fn catch_up(&mut self, x: &[u8], at: usize) {
        while self.heard < at {
            let b = x[self.heard];
            if self.seek(self.heard) {
                if self.header() {
                    self.head(b);
                } else {
                    let close = at - self.heard <= 32;
                    let pair = if self.ima { b.rotate_left(4) } else { b };
                    for v in [u32::from(pair) >> 4, u32::from(pair) & 15] {
                        if close {
                            self.aim();
                            self.nibble(v);
                        } else {
                            self.decoder();
                            let s = self.decode(v);
                            self.put(v, s);
                        }
                    }
                }
            }
            self.heard += 1;
        }
    }
    /// Whether the current byte is the last one of its frame.
    #[inline(always)]
    pub(crate) fn ends(&self) -> bool {
        if self.brr { self.place == 8 } else { self.place % 8 == 7 }
    }
    #[inline(always)]
    pub(crate) fn done(&mut self) {
        self.heard += 1;
    }
    /// Contexts of the next nibble (or header byte), and the two weight sets.
    #[inline(always)]
    pub(crate) fn contexts(&self, mix: impl Fn(u32, u32, u32) -> u32, volume: impl Fn(u32) -> u32) -> ([u32; 6], usize, usize) {
        let c = &self.sides[self.ch];
        let m = volume(c.miss as u32).min(47);
        let other = self.sides[..self.count].get(self.ch ^ 1);
        const OURS: u32 = 1 << 31;
        if self.header() {
            if self.ima {
                // The state goes on where the last block of the channel ended.
                let v = c.value as u32;
                let known = match self.place {
                    0 => v & 0xFF,
                    1 => v >> 8 & 0xFF,
                    2 => c.index as u32,
                    _ => 0,
                };
                let k = OURS | 1 << 29 | (self.place as u32) << 16 | known;
                let ctx = [
                    mix(0, k, 0),
                    mix(1, k | c.head << 8, 1),
                    mix(2, OURS | 1 << 29 | (self.place as u32) << 16, 2),
                    mix(3, OURS | 1 << 29 | (self.place as u32) << 16 | c.head, 3),
                    mix(4, k, 4),
                    mix(5, k | c.last << 8, 5),
                ];
                return (ctx, self.place, 7 << 8);
            }
            let o = other.map_or(0, |o| o.head);
            let h = c.head | OURS | 1 << 30;
            let ctx = [
                mix(0, h, 0),
                mix(1, h | o << 8, 1),
                mix(2, h | m << 8, 2),
                mix(3, h & !0xF0 | m << 8 | c.last << 16, 3),
                mix(4, h | c.last << 8, 4),
                mix(5, h & !0xFF | m << 8 | (o & 15) << 16, 5),
            ];
            return (ctx, 0, 7 << 8);
        }
        let e = (self.expect + 40) as u32;
        let hint = if self.ima { c.before } else { c.head >> 4 };
        let side = if self.ima { c.last | c.before << 4 } else { self.peak | (self.inside >> 1) << 4 };
        let first = (self.steps(self.parts[0]) + 40) as u32;
        let middle = (self.steps(self.parts[0] + self.parts[1]) + 40) as u32;
        let ctx = [
            mix(0, e | (m >> 1) << 8 | OURS, 0),
            mix(1, e | self.scale << 8 | OURS, 1),
            mix(2, e >> 1 | (first >> 1) << 8 | (m >> 2) << 16 | OURS, 2),
            mix(3, e >> 2 | c.last << 8 | hint << 12 | OURS, 3),
            mix(4, e >> 2 | side << 8 | u32::from(self.ima) << 16 | OURS, 4),
            mix(5, middle >> 1 | m << 8 | OURS, 5),
        ];
        (ctx, (e as usize / 5).min(15), (m as usize / 4).min(6) << 8)
    }
}

/// Step sizes of IMA-ADPCM.
const STEPS: [i32; 89] = crate::ncm5::STEPS;
