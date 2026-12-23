//! Adaptive indexed records. Decoder choices are explicit, independent of file names.
use crate::{
    asset_filter as filters,
    assets::{Container, Kind, Piece},
    fast,
    gc_thp::*,
};
pub const LIMIT: usize = 12 << 20;
/// Most slices in a recipe.
pub const MAX_PARTS: usize = 16384;

#[derive(Default)]
pub struct Workspace {
    thp: Option<ThpGopWorkspace>,
    fast: fast::FastWorkspace,
    dsp: crate::dsp::DspWorkspace,
    predict: crate::predict::PredictWorkspace,
    lz: crate::lz_hybrid::LzWorkspace,
    lzrange: Option<Box<crate::lzrange::LzRangeWorkspace>>,
    ncm: Option<Box<crate::ncm::NcmWorkspace>>,
    ncm5: Option<Box<crate::ncm5::Ncm5Workspace>>,
    yaz0: Option<Box<crate::gc_yaz0::NintendoYaz0Matcher>>,
    lz11: Option<Box<crate::lz11::Lz11Matcher>>,
    lz10: Option<Box<crate::lz10::Lz10Matcher>>,
    zlib: Option<Box<crate::zlib_repack::ZlibMatcher>>,
    n64: Option<Box<crate::n64::N64Workspace>>,
    slide: Option<Box<crate::mio0::SlideMatcher>>,
    dense: Option<Box<crate::model::GcNeuralModel>>,
}

fn neural(ws: &mut Workspace, x: &[u8], lag: u8) -> Vec<u8> {
    match lag {
        2 => fast::encode_lag_with::<2>(&mut ws.fast, x),
        4 => fast::encode_lag_with::<4>(&mut ws.fast, x),
        8 => fast::encode_lag_with::<8>(&mut ws.fast, x),
        16 => fast::encode_lag_with::<16>(&mut ws.fast, x),
        1 => fast::encode_lag_with::<1>(&mut ws.fast, x),
        _ => fast::encode_lag_with::<0>(&mut ws.fast, x),
    }
}
pub(crate) fn stored(x: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(x.len() + 1);
    v.push(0);
    v.extend(x);
    v
}
fn normal(ws: &mut Workspace, x: &[u8], kind: Kind, ctr: bool, modern: bool) -> Vec<u8> {
    if x.len() < 64 {
        return stored(x);
    }
    if x.iter().all(|&b| b == x[0]) {
        return vec![3, x[0]];
    }
    let noisy = filters::is_incompressible_fast(x);
    if noisy && kind == Kind::Data {
        return stored(x);
    }
    let (mut id, mut buf) = filters::apply_best_transform_with(&mut ws.lz, x, ctr);
    // Adapt the learning rate to repetition. High-entropy residuals benefit
    // from slower updates, while structured assets need faster adaptation.
    let mut lag = u8::from(!noisy && (id == 5 || id == 6 || kind != Kind::Audio));
    if lag == 1 && !matches!(id, 5 | 6) && buf.len() >= 4096 {
        let n = 1536;
        let baseline = neural(ws, &buf[..n], lag).len();
        let other = if modern && ctr && kind == Kind::Data && id == 0 && baseline * 100 > n * 86 {
            2
        } else {
            0
        };
        if neural(ws, &buf[..n], other).len() <= baseline {
            lag = other;
        }
    }
    let base = lag;
    let expert = match kind {
        Kind::Audio => 8,
        Kind::Texture => 16,
        Kind::Code => 4,
        _ => 0,
    };
    // Trial on a prefix. Preserve good LZ matches. For audio and textures
    // also compare native interleaved data with a lag-specific predictor.
    if expert > 0 && !matches!(id, 5 | 6) {
        let n = buf.len().min(2048);
        let mut best = neural(ws, &buf[..n], lag).len();
        let special = neural(ws, &x[..n], expert).len();
        if special + 4 < best {
            lag = expert;
            id = 0;
            buf.copy_from_slice(x);
            best = special;
        }
        if expert != 4 {
            let t = if expert == 8 { 4 } else { 8 };
            if id != t {
                let split = filters::encode_stride_split(x, expert as usize);
                // Pilot all planes, including high entropy residual lanes.
                let k = split.len() / expert as usize;
                let sample: Vec<_> = split
                    .chunks_exact(k)
                    .take(expert as usize)
                    .flat_map(|lane| lane.iter().take(n / expert as usize).copied())
                    .collect();
                let score = neural(ws, &sample, base).len() + n - sample.len();
                if score + 16 < best {
                    lag = base;
                    id = t;
                    buf = split;
                    best = score;
                }
            }
        }
        if noisy && best >= n {
            return stored(x);
        }
    }
    let payload = neural(ws, &buf, lag);
    if payload.len() + 7 >= x.len() {
        return stored(x);
    }
    let mut v = vec![1, lag, id];
    v.extend((buf.len() as u32).to_le_bytes());
    v.extend(payload);
    v
}

pub struct RecipeUnpacked {
    pub codec: u8,
    pub raw: Vec<u8>,
    pub patch: Vec<u8>,
}

/// Unpack a Yaz0 or LZ11/CPRS container into raw payload + compact sparse patch for global dedup.
pub fn unpack_container(
    ws: &mut Workspace,
    x: &[u8],
    container: Container,
) -> Option<RecipeUnpacked> {
    if x.len() < 512 {
        return None;
    }
    match container {
        Container::Yaz0 => {
            let parsed = crate::gc_yaz0::parse_yaz0(x)?;
            if parsed.raw.is_empty() || parsed.raw.len() > LIMIT || parsed.tail.len() > 65536 {
                return None;
            }
            let matcher = ws
                .yaz0
                .get_or_insert_with(|| Box::new(crate::gc_yaz0::NintendoYaz0Matcher::new()));
            let (mode, token_patch) =
                crate::gc_yaz0::encode_best_patch(matcher, &parsed.raw, &parsed.tokens);
            let mut patch = Vec::with_capacity(12 + parsed.tail.len() + token_patch.len());
            patch.extend_from_slice(&parsed.reserved8);
            // The rule shares the length of the tail, which needs 17 bits.
            let word = parsed.tail.len() as u32 | u32::from(mode) << 24;
            patch.extend_from_slice(&word.to_le_bytes());
            patch.extend_from_slice(&parsed.tail);
            patch.extend_from_slice(&token_patch);
            if patch.len() > LIMIT || patch.len() * 100 >= x.len() * 45 {
                return None;
            }
            Some(RecipeUnpacked {
                codec: 1,
                raw: parsed.raw,
                patch,
            })
        }
        Container::Lz11 => {
            let parsed = crate::lz11::parse_lz11(x)?;
            if parsed.raw.is_empty() || parsed.raw.len() > LIMIT {
                return None;
            }
            let matcher = ws
                .lz11
                .get_or_insert_with(|| Box::new(crate::lz11::Lz11Matcher::new()));
            let patch = crate::lz11::encode_patch_with(matcher, &parsed);
            if patch.len() > LIMIT || patch.len() * 100 >= x.len() * 50 {
                return None;
            }
            Some(RecipeUnpacked {
                codec: 2,
                raw: parsed.raw,
                patch,
            })
        }
        Container::Lz10 => {
            let parsed = crate::lz10::parse_lz10(x)?;
            if parsed.raw.is_empty() || parsed.raw.len() > LIMIT {
                return None;
            }
            let patch = crate::lz10::build_patch(&parsed);
            if patch.len() > LIMIT || patch.len() * 100 >= x.len() * 65 {
                return None;
            }
            let matcher = ws
                .lz10
                .get_or_insert_with(|| Box::new(crate::lz10::Lz10Matcher::new()));
            let check =
                crate::lz10::reconstruct_from_patch_with(matcher, &parsed.raw, &patch).ok()?;
            if check != x {
                return None;
            }
            Some(RecipeUnpacked {
                codec: 3,
                raw: parsed.raw,
                patch,
            })
        }
        Container::Zlib => {
            let parsed = crate::zlib_repack::parse_zlib(x, false)?;
            if parsed.raw.is_empty() || parsed.raw.len() > LIMIT {
                return None;
            }
            let patch = crate::zlib_repack::build_patch(&parsed);
            if patch.len() > LIMIT || patch.len() * 100 >= x.len() * 80 {
                return None;
            }
            let matcher = ws
                .zlib
                .get_or_insert_with(|| Box::new(crate::zlib_repack::ZlibMatcher::new()));
            let check =
                crate::zlib_repack::reconstruct_from_patch_with(matcher, &parsed.raw, &patch)
                    .ok()?;
            if check != x {
                return None;
            }
            Some(RecipeUnpacked {
                codec: 4,
                raw: parsed.raw,
                patch,
            })
        }
        Container::N64(order) => {
            let n64 = ws
                .n64
                .get_or_insert_with(|| Box::new(crate::n64::N64Workspace::default()));
            let (raw, patch) = crate::n64::unpack(n64, x, order)?;
            if raw.len() > LIMIT || patch.len() > LIMIT {
                return None;
            }
            Some(RecipeUnpacked {
                codec: 5,
                raw,
                patch,
            })
        }
        Container::Blz => {
            let slide = ws.slide.get_or_insert_with(Box::default);
            let (raw, patch) = crate::blz::unpack(slide, x)?;
            (crate::blz::rebuild(slide, &raw, &patch).ok()? == x).then_some(RecipeUnpacked {
                codec: 6,
                raw,
                patch,
            })
        }
        Container::None => None,
    }
}

/// Compress a recipe patch once (independent of final committed record IDs).
pub fn compress_recipe_patch(ws: &mut Workspace, patch: &[u8]) -> Vec<u8> {
    let mut best = normal(ws, patch, Kind::Data, false, true);
    if patch.len() >= 256 && best[0] != 3 {
        let lr = ws
            .lzrange
            .get_or_insert_with(|| Box::new(crate::lzrange::LzRangeWorkspace::default()));
        let payload = crate::lzrange::encode_with(lr, patch);
        if !payload.is_empty() && payload.len() + 2 < best.len() {
            let mut rec = Vec::with_capacity(payload.len() + 2);
            rec.push(10);
            rec.push(0);
            rec.extend_from_slice(&payload);
            best = rec;
        }
    }
    best
}

/// Compress a recipe patch using 100% pure-integer NCM (Record 21 / Record 3 / Record 0).
pub fn compress_recipe_patch_ncm(ws: &mut crate::ncm5::Ncm5Workspace, patch: &[u8]) -> Vec<u8> {
    crate::ncm5::encode_record(ws, patch, false)
}

/// Assemble Record 9 bytes from an already-compressed patch and final committed `refs`.
pub fn assemble_recipe_record(
    codec: u8,
    raw_len: usize,
    patch_len: usize,
    packed_patch: &[u8],
    refs: &[u32],
) -> Vec<u8> {
    let mut out = recipe_head(9, codec, raw_len, patch_len, packed_patch, refs.len());
    for id in refs {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

fn recipe_head(kind: u8, codec: u8, raw_len: usize, patch_len: usize, packed_patch: &[u8], count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(18 + packed_patch.len() + count * 12);
    out.extend_from_slice(&[kind, codec]);
    out.extend_from_slice(&(raw_len as u32).to_le_bytes());
    out.extend_from_slice(&(patch_len as u32).to_le_bytes());
    out.extend_from_slice(&(packed_patch.len() as u32).to_le_bytes());
    out.extend_from_slice(packed_patch);
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out
}

/// Record 24: a container whose unpacked data is in slices of blocks.
pub fn assemble_sliced_recipe(
    codec: u8,
    raw_len: usize,
    patch_len: usize,
    packed_patch: &[u8],
    parts: &[Part],
) -> Vec<u8> {
    let mut out = recipe_head(24, codec, raw_len, patch_len, packed_patch, parts.len());
    for p in parts {
        for v in [p.id, p.at, p.len] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
    }
    out
}

/// Slice of a block that holds unpacked data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub id: usize,
    pub at: usize,
    pub len: usize,
}

pub struct ParsedRecipe<'a> {
    pub codec: u8,
    pub raw_len: usize,
    pub patch_len: usize,
    pub packed_patch: &'a [u8],
    pub parts: Vec<Part>,
    /// Record 9 refers to whole blocks, and gives no length.
    whole: bool,
}

impl ParsedRecipe<'_> {
    /// Add a part to the unpacked data, from its block.
    pub fn append(&self, raw: &mut Vec<u8>, part: &Part, block: &[u8]) -> Result<()> {
        let slice = if self.whole { Some(block) } else { block.get(part.at..part.at + part.len) };
        let slice = slice.filter(|s| raw.len() + s.len() <= self.raw_len);
        raw.extend_from_slice(slice.ok_or("bad recipe slice")?);
        Ok(())
    }
}

/// Record 9 or 24: a container, as its unpacked data and a patch.
pub fn parse_recipe(mut data: &[u8]) -> Result<ParsedRecipe<'_>> {
    let kind = take(&mut data, 1)?[0];
    if !matches!(kind, 9 | 24) {
        return Err("expected recipe record".into());
    }
    let whole = kind == 9;
    let codec = take(&mut data, 1)?[0];
    if !matches!(codec, 1..=6) {
        return Err("unknown recipe codec".into());
    }
    let raw_len = number(&mut data)?;
    let patch_len = number(&mut data)?;
    let packed_patch_len = number(&mut data)?;
    if raw_len == 0 || raw_len > LIMIT || patch_len > LIMIT {
        return Err("bad recipe size".into());
    }
    let packed_patch = take(&mut data, packed_patch_len)?;
    let count = number(&mut data)?;
    if count == 0 || count > MAX_PARTS || data.len() != count * if whole { 4 } else { 12 } {
        return Err("bad recipe refs".into());
    }
    let mut parts = Vec::with_capacity(count);
    for _ in 0..count {
        let id = number(&mut data)?;
        let (at, len) = if whole { (0, 0) } else { (number(&mut data)?, number(&mut data)?) };
        if at > LIMIT || len > LIMIT {
            return Err("bad recipe slice".into());
        }
        parts.push(Part { id, at, len });
    }
    Ok(ParsedRecipe { codec, raw_len, patch_len, packed_patch, parts, whole })
}

pub fn finish_recipe(
    ws: &mut Workspace,
    rec: &ParsedRecipe<'_>,
    raw: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>> {
    if raw.len() != rec.raw_len {
        return Err("recipe raw length mismatch".into());
    }
    let patch = plain(ws, rec.packed_patch, rec.patch_len)?;
    let rebuilt = match rec.codec {
        1 => {
            let mut p = patch.as_slice();
            let reserved8: [u8; 8] = take(&mut p, 8)?.try_into().unwrap();
            let word = number(&mut p)?;
            let (tail_len, mode) = (word & 0xFF_FFFF, (word >> 24) as u8);
            if tail_len > 65536 || mode > crate::gc_yaz0::SLIDING {
                return Err("bad Yaz0 recipe tail".into());
            }
            let tail = take(&mut p, tail_len)?;
            let matcher = ws
                .yaz0
                .get_or_insert_with(|| Box::new(crate::gc_yaz0::NintendoYaz0Matcher::new()));
            matcher.mode = mode;
            crate::gc_yaz0::reconstruct_yaz0_from_patch_with(matcher, raw, &reserved8, p, tail)?
        }
        2 => {
            let matcher = ws
                .lz11
                .get_or_insert_with(|| Box::new(crate::lz11::Lz11Matcher::new()));
            crate::lz11::reconstruct_from_patch_with(matcher, raw, &patch)?
        }
        3 => {
            let matcher = ws
                .lz10
                .get_or_insert_with(|| Box::new(crate::lz10::Lz10Matcher::new()));
            crate::lz10::reconstruct_from_patch_with(matcher, raw, &patch)?
        }
        4 => {
            let matcher = ws
                .zlib
                .get_or_insert_with(|| Box::new(crate::zlib_repack::ZlibMatcher::new()));
            crate::zlib_repack::reconstruct_from_patch_with(matcher, raw, &patch)?
        }
        5 => {
            let n64 = ws
                .n64
                .get_or_insert_with(|| Box::new(crate::n64::N64Workspace::default()));
            crate::n64::rebuild(n64, raw, &patch, expected_len)?
        }
        6 => crate::blz::rebuild(ws.slide.get_or_insert_with(Box::default), raw, &patch)?,
        _ => return Err("unknown recipe codec".into()),
    };
    if rebuilt.len() != expected_len {
        return Err("bad recipe output length".into());
    }
    Ok(rebuilt)
}

// Keep legacy GCA1 encoding unchanged. GCA3 is required for periodic DSP records;
// GCA4 is emitted only when Record 7 (GameCube LFG), Record 8 (inline Yaz0) or Record 9 (dedup recipe) occurs.
pub fn adaptive(
    ws: &mut Workspace,
    x: &[u8],
    piece: &Piece,
    ctr: bool,
    score: Option<usize>,
    smart: bool,
) -> Vec<u8> {
    if !piece.video.is_empty() || x.len() < 512 || x.iter().all(|&b| b == x[0]) {
        return encode(ws, x, piece, ctr);
    }
    // Record 7: 32 KiB GameCube LFG junk block -> 69 bytes (475:1 lossless)
    if !ctr && x.len() == crate::gc_lfg::LFG_BLOCK_SIZE {
        if let Some(seed) = crate::gc_lfg::detect_lfg_block(x) {
            let mut out = Vec::with_capacity(1 + crate::gc_lfg::LFG_SEED_BYTES);
            out.push(7);
            for w in seed {
                out.extend(w.to_be_bytes());
            }
            return out;
        }
    }
    // Record 6: 8-byte periodic DSP-ADPCM predictor (both 3DS and GameCube!)
    if ctr || matches!(piece.kind, Kind::Audio | Kind::Data) {
        if let Some(phase) = crate::dsp::phase(x) {
            let trial = crate::dsp::encode_with(&mut ws.dsp, x, phase);
            if trial.len() < x.len() {
                return trial;
            }
        }
    }
    // Fast entropy gate BEFORE running heavy codecs!
    // Skips encrypted Wii/3DS partitions and random blobs at >4 GB/s.
    if piece.kind == Kind::Data && score.is_none() && filters::is_incompressible_fast(x) {
        return stored(x);
    }

    // Record 10 (GCA4): universal pure-integer LzRange (LZMA-class) + cross-arch pre-filters.
    // Runs FIRST: crushes structured game data (any console/PC) and decodes 5x-10x faster than bit-neural.
    let (filt_id, filt_buf) = filters::select_lzrange_filter(x, ctr);
    let lr_in = filt_buf.as_deref().unwrap_or(x);
    let lr_payload = {
        let lr = ws
            .lzrange
            .get_or_insert_with(|| Box::new(crate::lzrange::LzRangeWorkspace::default()));
        crate::lzrange::encode_with(lr, lr_in)
    };
    if lr_payload.is_empty() && piece.kind != Kind::Audio {
        return stored(x);
    }
    let mut best = if !lr_payload.is_empty() && lr_payload.len() + 2 < x.len() {
        let mut rec = Vec::with_capacity(lr_payload.len() + 2);
        rec.push(10);
        rec.push(filt_id);
        rec.extend_from_slice(&lr_payload);
        rec
    } else {
        stored(x)
    };

    if smart && ctr && !matches!(filt_id, 1..=4) {
        let stride = crate::selector::delta(x);
        if stride != 0 {
            let filter = if stride == 2 { 6 } else { 5 };
            if filter != filt_id {
                let residual = filters::encode_stride_delta(x, stride);
                let candidate =
                    crate::lzrange::encode_with(ws.lzrange.as_mut().unwrap(), &residual);
                if !candidate.is_empty() && candidate.len() + 2 < best.len() {
                    best.clear();
                    best.extend([10, filter]);
                    best.extend(candidate);
                }
            }
        }
    }
    // Fast-accept when LzRange already achieved strong compression on non-audio data:
    // - On large super-blocks (>256 KiB), accept whenever LzRange shrank >=10% (much tighter & faster than bit-neural).
    // - On 3DS textures (ETC1A4 16-byte blocks), require >=50% shrink before skipping neural stride-16.
    // - On other blocks, require >=28% shrink so audio/noisy residuals still compete with neural models!
    let lz_strong = best[0] == 10
        && piece.kind != Kind::Audio
        && ((x.len() > 262_144 && best.len() * 100 < x.len() * 90)
            || best.len() * 100
                < x.len()
                    * if ctr && piece.kind == Kind::Texture {
                        50
                    } else {
                        72
                    });
    if lz_strong {
        return best;
    }

    // Fallback/competition with sparse neural (Record 1), byte predictor (Record 4) and dense (Record 5)
    // for audio, ETC1A4 textures, and high-entropy residuals where neural beats LZ — guarantees zero regressions!
    let norm = normal(ws, x, piece.kind, ctr, true);
    if norm.len() < best.len() {
        best = norm;
    }
    if best[0] == 3 {
        return best;
    }
    let sample = &x[..x.len().min(2048)];
    let byte_size = if let Some(s) = score {
        s
    } else if best[0] == 10 && best.len() * 100 < x.len() * 88 {
        sample.len()
    } else {
        crate::predict::encode_with(&mut ws.predict, sample).len()
    };
    if byte_size * 8 < sample.len() * 7 && byte_size * x.len() < best.len() * sample.len() {
        let buf = crate::predict::encode_with(&mut ws.predict, x);
        if buf.len() + 1 < best.len() {
            best = vec![4];
            best.extend(buf);
        }
    }
    // Use the SIMD context mixer selectively on small structured code/texture
    // residuals; require >=6% gain over LzRange to keep decompression ultra-fast.
    if matches!(piece.kind, Kind::Texture | Kind::Code)
        && x.len() >= 4096
        && x.len() <= 65_536
        && best.len() * 4 > x.len()
        && best.len() * 100 < x.len() * 80
        && byte_size * 8 < sample.len() * 7
    {
        let m = ws
            .dense
            .get_or_insert_with(|| Box::new(crate::model::GcNeuralModel::new()));
        m.profile = 2;
        let y = crate::format::compress_chunk_neural_with(m, x);
        if y.len() * 100 < best.len() * 94 {
            best = vec![5];
            best.extend(y);
        }
    }
    best
}
pub fn encode(ws: &mut Workspace, x: &[u8], p: &Piece, ctr: bool) -> Vec<u8> {
    if p.video.is_empty() {
        return normal(ws, x, p.kind, ctr, false);
    }
    let mut rest = Vec::new();
    let mut images = Vec::new();
    let mut cursor = 0;
    let mut v = vec![2, p.video.len() as u8];
    for &(start, n) in &p.video {
        v.extend((start as u32).to_le_bytes());
        rest.extend(&x[cursor..start]);
        cursor = start + n;
        images.push(&x[start..cursor]);
    }
    rest.extend(&x[cursor..]);
    let video = compress_thp_gop_with(ws.thp.get_or_insert_with(ThpGopWorkspace::new), &images);
    v.extend((video.len() as u32).to_le_bytes());
    v.extend(video);
    v.extend((rest.len() as u32).to_le_bytes());
    v.extend(normal(ws, &rest, Kind::Audio, false, false));
    if v.len() >= x.len() {
        stored(x)
    } else {
        v
    }
}
type Result<T> = std::result::Result<T, String>;
fn take<'a>(p: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (x, tail) = p.split_at_checked(n).ok_or("short record")?;
    *p = tail;
    Ok(x)
}
fn number(p: &mut &[u8]) -> Result<usize> {
    Ok(u32::from_le_bytes(take(p, 4)?.try_into().unwrap()) as usize)
}
pub fn decode_ncm_base(ws: &mut Workspace, data: &[u8], base: &[u8], n: usize) -> Result<Vec<u8>> {
    if data.first() == Some(&23) {
        return crate::solid::slice(data, base, n).map(<[u8]>::to_vec);
    }
    if data.first() == Some(&22) {
        let ncm = ws.ncm5.get_or_insert_with(Default::default);
        return crate::ncm5::decode_base_record(ncm, data, base, n);
    }
    let ncm = ws
        .ncm
        .get_or_insert_with(|| Box::new(crate::ncm::NcmWorkspace::new()));
    crate::ncm::decode_base_record(ncm, data, base, n)
}

fn plain(ws: &mut Workspace, mut data: &[u8], n: usize) -> Result<Vec<u8>> {
    match take(&mut data, 1)?[0] {
        21 => {
            let ncm = ws.ncm5.get_or_insert_with(Default::default);
            crate::ncm5::decode_record(ncm, data, n)
        }
        19 => {
            let ncm = ws
                .ncm
                .get_or_insert_with(|| Box::new(crate::ncm::NcmWorkspace::new()));
            crate::ncm::decode_record(ncm, data, n)
        }
        17 => crate::pcm::decode(data, n),
        18 => crate::pcm::shifted(data, n),
        14 => crate::scan_net::decode(data, n),
        13 => crate::expert::decode(data, n),
        11 => crate::neural::decode(data, n),
        7 => {
            if n != crate::gc_lfg::LFG_BLOCK_SIZE || data.len() != crate::gc_lfg::LFG_SEED_BYTES {
                return Err("bad LFG record".into());
            }
            let mut seed = [0u32; crate::gc_lfg::LFG_SEED_WORDS];
            for (i, w) in seed.iter_mut().enumerate() {
                *w = u32::from_be_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
            }
            let mut out = vec![0u8; n];
            crate::gc_lfg::lfg_generate_bytes(&seed, 0, &mut out);
            Ok(out)
        }
        8 => {
            let reserved8: [u8; 8] = take(&mut data, 8)?.try_into().unwrap();
            let tail_len = number(&mut data)?;
            if tail_len > 65536 {
                return Err("bad Yaz0 tail size".into());
            }
            let tail = take(&mut data, tail_len)?;
            let raw_len = number(&mut data)?;
            let packed_raw_len = number(&mut data)?;
            if raw_len == 0 || raw_len > LIMIT {
                return Err("bad Yaz0 raw size".into());
            }
            let packed_raw = take(&mut data, packed_raw_len)?;
            let patch_len = number(&mut data)?;
            if patch_len > LIMIT {
                return Err("bad Yaz0 patch size".into());
            }
            let raw = plain(ws, packed_raw, raw_len)?;
            let patch = plain(ws, data, patch_len)?;
            let matcher = ws
                .yaz0
                .get_or_insert_with(|| Box::new(crate::gc_yaz0::NintendoYaz0Matcher::new()));
            matcher.mode = crate::gc_yaz0::NEAR_SEARCH;
            let rebuilt = crate::gc_yaz0::reconstruct_yaz0_from_patch_with(
                matcher, &raw, &reserved8, &patch, tail,
            )?;
            if rebuilt.len() != n {
                return Err("bad Yaz0 length".into());
            }
            Ok(rebuilt)
        }
        10 => {
            let filter_id = take(&mut data, 1)?[0];
            if data.len() < 4 {
                return Err("bad LzRange record".into());
            }
            let lr = ws
                .lzrange
                .get_or_insert_with(|| Box::new(crate::lzrange::LzRangeWorkspace::default()));
            let raw = crate::lzrange::decode_with(lr, data, n)?;
            let out = filters::revert_lzrange_filter(filter_id, raw)?;
            if out.len() != n {
                return Err("bad LzRange length".into());
            }
            Ok(out)
        }
        6 => crate::dsp::decode_with(&mut ws.dsp, data, n),
        4 if data.len() >= 4 => Ok(crate::predict::decode_with(&mut ws.predict, data, n)),
        5 if data.len() >= 4 => {
            let m = ws
                .dense
                .get_or_insert_with(|| Box::new(crate::model::GcNeuralModel::new()));
            m.profile = 2;
            Ok(crate::format::decompress_chunk_neural_with(m, data, n))
        }
        0 if data.len() == n => Ok(data.to_vec()),
        3 if data.len() == 1 => Ok(vec![data[0]; n]),
        1 => {
            let h = take(&mut data, 2)?;
            let size = number(&mut data)?;
            if size > n || data.len() < 4 {
                return Err("bad neural record".into());
            }
            let buf = match h[0] {
                0 => fast::decode_lag_with::<0>(&mut ws.fast, data, size),
                1 => fast::decode_lag_with::<1>(&mut ws.fast, data, size),
                2 => fast::decode_lag_with::<2>(&mut ws.fast, data, size),
                4 => fast::decode_lag_with::<4>(&mut ws.fast, data, size),
                8 => fast::decode_lag_with::<8>(&mut ws.fast, data, size),
                16 => fast::decode_lag_with::<16>(&mut ws.fast, data, size),
                _ => return Err("unknown predictor".into()),
            };
            if matches!(h[1], 5 | 6) && number(&mut buf.as_slice())? != n {
                return Err("invalid LZ length".into());
            }
            let raw = filters::revert_transform(h[1], buf)?;
            if raw.len() != n {
                return Err("invalid transformed length".into());
            }
            Ok(raw)
        }
        _ => Err("invalid record".into()),
    }
}
pub fn decode(ws: &mut Workspace, mut data: &[u8], n: usize) -> Result<Vec<u8>> {
    if data.first() != Some(&2) {
        return plain(ws, data, n);
    }
    let count = take(&mut data, 2)?[1] as usize;
    if !(1..=16).contains(&count) {
        return Err("bad THP count".into());
    }
    let mut starts = Vec::new();
    for _ in 0..count {
        starts.push(number(&mut data)?);
    }
    let size = number(&mut data)?;
    let payload = take(&mut data, size)?;
    let m = number(&mut data)?;
    if m > n {
        return Err("bad THP residual".into());
    }
    let residual = plain(ws, data, m)?;
    let mut rest = residual.as_slice();
    let frames = decompress_thp_gop_with(ws.thp.get_or_insert_with(ThpGopWorkspace::new), payload)?;
    if frames.len() != count {
        return Err("THP count mismatch".into());
    }
    let mut out = Vec::with_capacity(n);
    for (pos, image) in starts.into_iter().zip(frames) {
        let gap = pos.checked_sub(out.len()).ok_or("THP overlap")?;
        out.extend(take(&mut rest, gap)?);
        out.extend(image);
    }
    out.extend(rest);
    if out.len() != n {
        return Err("bad THP size".into());
    }
    Ok(out)
}

#[test]
fn raw_neurons_and_thp_residuals() {
    let mut ws = Workspace::default();
    let x: Vec<_> = (0..32769).map(|i| ((i % 8) * 5) as u8).collect();
    for lag in [0, 1, 2, 4, 8, 16] {
        let mut data = vec![1, lag, 0];
        data.extend((x.len() as u32).to_le_bytes());
        data.extend(neural(&mut ws, &x, lag));
        assert_eq!(plain(&mut ws, &data, x.len()).unwrap(), x);
    }
    let piece = Piece {
        start: 0,
        end: x.len(),
        kind: Kind::Audio,
        video: vec![(30, 90), (1024, 180)],
        container: Container::None,
    };
    let enc = encode(&mut ws, &x, &piece, false);
    assert_eq!(enc[0], 2);
    assert_eq!(decode(&mut ws, &enc, x.len()).unwrap(), x);
}

// Try reversible prefilters on complete records. Existing records win ties.
pub fn internal_trial(ws: &mut Workspace, x: &[u8], texture: bool, best: &mut Vec<u8>) {
    if x.len() > 1 << 20 || best.len() * 12 < x.len() {
        return;
    }
    for id in if texture { [9, 10] } else { [7, 8] } {
        if best.starts_with(&[10, id]) {
            continue;
        }
        let input = match id {
            7 => filters::encode_stride_split(x, 4),
            8 => filters::encode_stride_split(x, 8),
            9 => filters::encode_stride_split(x, 16),
            _ => filters::halves(x, false),
        };
        let lr = ws
            .lzrange
            .get_or_insert_with(|| Box::new(crate::lzrange::LzRangeWorkspace::default()));
        let b = crate::lzrange::encode_with(lr, &input);
        if !b.is_empty() && b.len() + 2 < best.len() {
            best.clear();
            best.extend([10, id]);
            best.extend(b)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_slices_are_checked() {
        let parts = [Part { id: 3, at: 5, len: 10 }, Part { id: 1, at: 0, len: 4 }];
        let good = assemble_sliced_recipe(1, 14, 7, &[8; 9], &parts);
        let rec = parse_recipe(&good).unwrap();
        assert_eq!((rec.codec, rec.raw_len, rec.patch_len, rec.packed_patch), (1, 14, 7, &[8; 9][..]));
        assert_eq!(rec.parts, parts);
        let block: Vec<u8> = (0..15).collect();
        let mut raw = Vec::new();
        rec.append(&mut raw, &parts[0], &block).unwrap();
        assert!(rec.append(&mut raw.clone(), &parts[0], &block).is_err(), "more than the raw size");
        assert!(rec.append(&mut vec![], &parts[0], &block[..14]).is_err(), "outside of the block");
        rec.append(&mut raw, &parts[1], &block).unwrap();
        assert_eq!(raw, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0, 1, 2, 3]);
        for cut in 0..good.len() {
            assert!(parse_recipe(&good[..cut]).is_err());
        }
        // Blocks of record 9 are taken whole.
        let old = assemble_recipe_record(2, 15, 0, &[], &[7]);
        let rec = parse_recipe(&old).unwrap();
        let mut raw = Vec::new();
        rec.append(&mut raw, &rec.parts[0], &block).unwrap();
        assert_eq!((rec.parts[0].id, raw), (7, block));
    }
}
