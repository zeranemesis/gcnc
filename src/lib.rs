pub mod archive;
mod asset_filter;
mod assets;
mod blz;
mod coder;
pub mod collection;
mod dedup;
mod disc_lz;
mod dsp;
mod expert;
mod fast;
mod features;
mod fixed;
mod follow;
pub mod format;
mod frames;
pub mod gc_disc;
pub mod gc_lfg;
mod gc_thp;
mod gc_yaz0;
mod gpu;
pub mod grouping;
pub mod integrity;
mod kinds;
mod lz10;
mod lz11;
mod lz_hybrid;
mod lzrange;
mod mio0;
mod mix;
mod model;
mod n64;
pub mod ncm;
pub mod ncm5;
mod neural;
mod pcm;
mod positions;
mod ppc_filter;
mod rvz;
mod refpack;
mod rnc;
mod scan_net;
mod scan_symbols;
mod selector;
mod studio_lz;
mod temporal;
pub mod tracks;
mod unzip;
mod zstd;
mod weights;
mod zlib_repack;

#[cfg(target_os = "android")]
mod android;
mod predict;
pub mod reader;
pub mod recovery;
pub mod solid;
pub fn default_threads() -> usize {
    let n = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    n.min(if cfg!(target_os = "android") { 4 } else { 32 })
}

/// Normalize output parent directory so bare filenames like `"out.gcnc"`
/// resolve to `"."` instead of an empty path `""`.
pub(crate) fn temp_dir_for(path: &std::path::Path) -> &std::path::Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => std::path::Path::new("."),
    }
}
