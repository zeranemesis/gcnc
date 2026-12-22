//! Causal baseline 4:2:0 JPEG symbol stream, without byte stuffing.
//! Model inputs are computed only from already reconstructed symbols.
use std::sync::OnceLock;
pub const ROWS: usize = 272;
pub const CODES: [&[u8; 3072]; 3] = [
    include_bytes!("../training/jpeg_codes.bin"),
    include_bytes!("../training/jpeg_codes2.bin"),
    include_bytes!("../training/jpeg_codes3.bin"),
];
pub fn code(id: usize, table: usize, s: u8) -> (u32, u32) {
    let i = (table * 256 + s as usize) * 3;
    (
        CODES[id][i] as u32,
        u16::from_le_bytes([CODES[id][i + 1], CODES[id][i + 2]]) as u32,
    )
}
fn lookup(id: usize) -> &'static [u16] {
    static LUT: [OnceLock<Vec<u16>>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    LUT[id].get_or_init(|| {
        let mut v = vec![0; 4 << 16];
        for t in 0..4 {
            for s in 0..=255 {
                let (len, bits) = code(id, t, s);
                if len == 0 {
                    continue;
                }
                let first = (t << 16) + ((bits as usize) << (16 - len));
                v[first..first + (1 << (16 - len))].fill(((len as u16) << 8) + s as u16)
            }
        }
        v
    })
}
#[derive(Default)]
pub struct Context {
    block: usize,
    k: usize,
    prev: usize,
    used: usize,
    density: [usize; 2],
    dc: [usize; 2],
}
pub fn table(row: usize) -> usize {
    if row < 16 {
        row >> 3
    } else {
        2 + ((row - 16) >> 7)
    }
}
impl Context {
    #[inline(always)]
    pub fn row(&self) -> usize {
        let c = usize::from(self.block >= 4);
        if self.k == 0 {
            return c * 8 + self.dc[c];
        }
        let band = match self.k {
            1 => 0,
            2 => 1,
            3..=5 => 2,
            6..=9 => 3,
            10..=15 => 4,
            16..=24 => 5,
            25..=35 => 6,
            _ => 7,
        };
        16 + c * 128 + band * 16 + self.prev * 4 + self.density[c]
    }
    #[inline(always)]
    pub fn step(&mut self, s: u8) {
        let c = usize::from(self.block >= 4);
        let size = (s & 15) as usize;
        if self.k == 0 {
            self.dc[c] = size.min(7);
            self.k = 1;
            self.used = 0;
        } else {
            self.k += 1 + (s >> 4) as usize;
            self.used += 1;
            if s == 0 || self.k >= 64 {
                self.density[c] = match self.used {
                    0..=1 => 0,
                    2..=4 => 1,
                    5..=12 => 2,
                    _ => 3,
                };
                self.k = 0;
                self.block = if self.block == 5 { 0 } else { self.block + 1 };
            }
        }
        self.prev = size.saturating_sub(1).min(3);
    }
}
pub fn parse(id: usize, x: &[u8], mut emit: impl FnMut(usize, u8, u32)) -> usize {
    let mut state = Context::default();
    let lut = lookup(id);
    let mut pos = 0;
    while pos / 8 + 5 <= x.len() {
        let off = pos / 8;
        let data = u32::from_be_bytes(x[off..off + 4].try_into().unwrap()) << (pos & 7);
        let row = state.row();
        let entry = lut[(table(row) << 16) + (data >> 16) as usize];
        if entry == 0 {
            break;
        }
        let len = (entry >> 8) as u32;
        let s = entry as u8;
        let n = (s & 15) as u32;
        // JPEG codes with 16-bit prefixes carry at most ten extra bits.
        if len + n + (pos & 7) as u32 > 32 {
            let fifth = x[off + 4] as u32;
            let full = ((data as u64) << 8) | ((fifth as u64) << (pos & 7));
            emit(row, s, ((full >> (40 - len - n)) as u32) & ((1 << n) - 1));
        } else {
            emit(row, s, (data >> (32 - len - n)) & ((1 << n) - 1));
        }
        pos += (len + n) as usize;
        state.step(s);
    }
    pos
}
