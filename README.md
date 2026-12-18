# `gcnc` — GameCube Neural Compressor

A **from-scratch, 100% deterministic, zero-dependency** lossless compressor written in pure Rust (`std` only) and specialized for **Nintendo GameCube** disc images (`.iso` / `.gcm`) and binaries (`.dol`).

> **Zero floating-point (`f32`/`f64`) anywhere in the codec.** Every neural weight, activation LUT, entropy coder step, and transform uses strictly integer fixed-point arithmetic — guaranteeing **bit-exact identical archives and lossless reconstruction** across x86_64, ARM64, Windows, Linux, macOS, and any thread count.

---

## Benchmarks (100% Lossless, Bit-Exact Verified)

Measured on a 14-thread CPU (`cargo build --release`), comparing raw GameCube ISOs (`1,459,978,240` bytes = `1,392.34 MiB`) against Dolphin `.rvz` and `gcnc` v0.8:

### Super Mario Sunshine (Europe)
| Format | Size | % of ISO | vs `.rvz` | Compress | Decompress | Integrity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Raw ISO | 1,392.34 MiB | 100.00% | — | — | — | — |
| Dolphin `.rvz` | 1,014.46 MiB | 72.86% | baseline | — | — | — |
| **`gcnc` v0.8** | **465.34 MiB** | **33.42%** | **-54.13% (-549.1 MiB)** | **49.0 s (28.4 MB/s)** | **42.9 s (32.4 MB/s)** | **BIT-EXACT OK** |

* Stage 0B (`.thp` MJPEG lossless DCT): 31,938 frames (`761.54 MiB` → `339.36 MiB`, **-55.4% lossless**)
* Stage 0A (`Yaz0` `.szs` bit-exact unpack): 147 files (`260.22 MiB` → `452.35 MiB` raw, `5.06 MiB` sparse patch)
* Stage 1 (`LFG` junk elimination): 8,321 blocks (`260.03 MiB` → `0.54 MiB` seeds)
* Stage 2 (Parallel FastCDC dedup): `489.97 MiB` → `109.63 MiB` unique (**-380.34 MiB** cross-episode duplicates removed)

### Animal Crossing (Europe)
| Format | Size | % of ISO | vs `.rvz` | Compress | Decompress | Integrity |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Raw ISO | 1,392.34 MiB | 100.00% | — | — | — | — |
| Dolphin `.rvz` | 84.82 MiB | 6.09% | baseline | — | — | — |
| **`gcnc` v0.8** | **47.37 MiB** | **3.40%** | **-44.15% (-37.5 MiB)** | **11.64 s (119.6 MB/s)** | **10.88 s (128.0 MB/s)** | **BIT-EXACT OK** |

### GameCube PowerPC Executable (`sqrxz-gc.dol`, 1,023,136 bytes)
| Format | Size | % of original | Compress | Decompress |
| :--- | :--- | :--- | :--- | :--- |
| ZIP (Deflate) | 545,359 B | 53.30% | — | — |
| **`gcnc` v0.8** | **505,183 B** | **49.38% (-40.2 KiB vs ZIP)** | **0.29 s (3.39 MB/s)** | **0.24 s (4.14 MB/s)** |

---

## Architecture (`.gcnc` v8 Pipeline)

Everything is built from scratch with **zero external crates**:

1. **Stage 0A — Bit-Exact `Yaz0` (`.szs`) Unpacking ([`src/gc_yaz0.rs`](src/gc_yaz0.rs))**
   * Locates `.szs` archives via the GameCube FST, unpacks them in parallel, and stores only a tiny (~2.4%) sparse token-mismatch patch against Nintendo's canonical Yaz0 matcher — exposing massive cross-scene duplication across episodes.
2. **Stage 0B — Lossless `.thp` MJPEG Video & ADPCM Partitioning ([`src/gc_thp.rs`](src/gc_thp.rs))**
   * Separates `.thp` files into MJPEG frames, contiguous DSP ADPCM audio (8-byte lane-split), and header skeleton.
   * Losslessly decodes Baseline JPEG Huffman scans (without `0xFF 0x00` stuffing) into exact quantized 8×8 integer DCT coefficients (no IDCT, no floats), deduplicates JPEG headers, and encodes GOPs of 32 frames in parallel with **per-MCU `±1` integer motion compensation**, 6-bit `last_nz` tree coding, and a context-adaptive binary range coder.
3. **Stage 1 — GameCube `LFG` Junk Elimination ([`src/gc_lfg.rs`](src/gc_lfg.rs))**
   * Mathematically inverts Nintendo's 521-word XOR Lagged Fibonacci Generator (including the 2-bit shift quirk) to recover exact 68-byte seeds from 32 KiB junk sectors (481:1 lossless ratio).
4. **Stage 2 — Deterministic Parallel FastCDC Deduplication ([`src/dedup.rs`](src/dedup.rs))**
   * Gear-hash content-defined chunking (~1 KiB average) in parallel 16 MiB stripes with full byte verification, eliminating shifted duplicates across multi-language `.tgc` mini-discs and unpacked `.szs` levels.
5. **Stage 3 — GameCube Asset Filters + Pure-Integer AVX2 Neural Core ([`src/model.rs`](src/model.rs), [`src/asset_filter.rs`](src/asset_filter.rs), [`src/ppc_filter.rs`](src/ppc_filter.rs), [`src/lz_hybrid.rs`](src/lz_hybrid.rs))**
   * Reversible per-chunk transforms: PowerPC 32-bit Big-Endian relative branch filter (`b`/`bl`), LZ77 5-stream hybrid pre-transform, Stride-2/4 delta, Stride-8 lane split (`CMPR` textures / `DSP ADPCM`), and fast pure-integer Shannon entropy gating.
   * **32-head integer MLP** (`i32x8` AVX2-accelerated, bit-exact identical to scalar) with 7 GameCube-aware context models (`StateMap`s) + 2-tier LZ matcher + conditional `tanh` hidden-layer short-circuit + long-match short-circuit + integer SSE calibration + carryless 32-bit binary range coder ([`src/coder.rs`](src/coder.rs), [`src/fixed.rs`](src/fixed.rs)).

---

## Build & Usage

Requires Rust (2021 edition, no external crates needed):

```bash
cargo build --release
```

### Commands

```bash
# Compress a GameCube ISO or binary (.dol, asset, etc.)
./target/release/gcnc compress game.iso game.gcnc [chunk_kb] [threads]

# Decompress and verify bit-exact FNV-1a checksum
./target/release/gcnc decompress game.gcnc restored.iso [threads]

# End-to-end benchmark (compress + decompress + byte-for-byte verification)
./target/release/gcnc bench game.iso [chunk_kb] [threads]

# Inspect a GameCube ISO (header, DOL, FST file breakdown, LFG junk stats)
./target/release/gcnc inspect game.iso
```

### Run Unit Tests

```bash
cargo test --release
```

---

## License

MIT — see [LICENSE](LICENSE).
