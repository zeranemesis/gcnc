#![allow(dead_code)]
#[path = "../src/asset_filter.rs"]
mod asset_filter;
#[path = "../src/coder.rs"]
mod coder;
#[path = "../src/features.rs"]
mod features;
#[path = "../src/lz_hybrid.rs"]
mod lz_hybrid;
#[path = "../src/lzrange.rs"]
mod lzrange;
#[path = "../src/ppc_filter.rs"]
mod ppc_filter;
use std::io::{Read, Seek, SeekFrom};
fn main() {
    let mut ws = lzrange::LzRangeWorkspace::default();
    for p in std::env::args().skip(1) {
        let mut f = std::fs::File::open(p).unwrap();
        let size = f.metadata().unwrap().len();
        let mut x = [0; 16384];
        for i in 0..384 {
            f.seek(SeekFrom::Start((size - 16384) * i / 384)).unwrap();
            f.read_exact(&mut x).unwrap();
            if x.iter().all(|&b| b == x[0]) {
                continue;
            }
            let mut sizes = Vec::new();
            for stride in [0, 2, 4] {
                let bytes = if stride == 0 {
                    x.to_vec()
                } else {
                    asset_filter::encode_stride_delta(&x, stride)
                };
                let v = lzrange::encode_with(&mut ws, &bytes);
                sizes.push(if v.is_empty() { 16384 } else { v.len() });
            }
            for v in features::features(&x[..2048]) {
                print!("{v} ");
            }
            println!("{} {} {}", sizes[0], sizes[1], sizes[2]);
        }
    }
}
