#[path = "../src/scan_symbols.rs"]
mod scan;
use std::io::{Read, Write};
fn main() {
    let mut counts = vec![0u64; scan::ROWS * 256];
    let mut src = std::io::stdin().lock();
    let mut len = [0u8; 4];
    while src.read_exact(&mut len).is_ok() {
        let n = u32::from_le_bytes(len) as usize;
        assert!(n <= 1 << 20);
        let mut b = vec![0; n];
        src.read_exact(&mut b).unwrap();
        scan::parse(
            std::env::args().nth(1).unwrap().parse().unwrap(),
            &b,
            |row, s, _| counts[row * 256 + s as usize] += 1,
        );
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for c in counts {
        out.write_all(&c.to_le_bytes()).unwrap()
    }
}
