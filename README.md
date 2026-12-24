# Native Neuro 0.26.0

*Formerly GCNC. Archives keep the `.gcnc` extension, and the C library keeps its `gcnc_` names.*

See [Guide français](docs/GUIDE-FR.md) and [local measurements](docs/RESULTATS.html).
Cross-platform deterministic pure-integer neural compressor targeting Windows (`x64`, `x86`, `arm64`),
Linux, macOS, Android (API 26+, 16 KiB page-aligned `arm64-v8a`, `armeabi-v7a`, `x86_64`, `x86`),
iOS (`staticlib`) and WebAssembly (`wasm32-wasip1`).

## Neural engine v5 (`GC14` / `ncm`) in 0.26

- **NCM v5 (`src/ncm5.rs`)**: online-learned pure-integer logistic mixing, no LZ77 and no embedded weights. One generic coder
  serves encoding and decoding, with scalar and AVX2 paths tested bit-identical (the NEON path is written but not run yet). Records 21 (standalone) and 22 (with a base).
- **Sound**: online linear neurons follow the decoder of IMA, ADX, DTK, DSP, N64 and JAudio ADPCM, and predict 8 and 16-bit PCM.
- **Cartridge streams**: N64 `MIO0`/`Yay0`/`Yaz0`/gzip/zlib/headerless DEFLATE, DS and GBA `LZ10`/`LZ11`, DS `BLZ` programs,
  all rebuilt byte for byte (`src/n64.rs`, `src/mio0.rs`, `src/blz.rs`).
- **RNC ProPack** (methods 1 and 2) and **RefPack** (Electronic Arts) streams are unpacked and rebuilt byte for byte (`src/rnc.rs`, `src/refpack.rs`).
- **DEFLATE streams** (zlib, gzip, headerless) are isolated in every kind of image before any cut.
- **3DS**: the archives of Level-5, Good-Feel (`GFCP`) and CRI (`CRILAYLA`) are unpacked and rebuilt byte for byte (`src/studio_lz.rs`), and
  more `Yaz0` and `LZ11` encoders are modelled exactly. Unpacked files share long blocks; recipes (record 24) refer
  to slices of them.
- **Mario & Luigi (3DS)**: the files of `BG4` archives, and the packed main program of 3DS games, are unpacked and rebuilt byte for byte (`src/blz.rs`).
- **Sorted blocks**: unpacked data that repeats itself, then data of the same kind, goes side by side (`src/kinds.rs`), whatever its place in the game.
- **3DS and DS sound**: DSP and IMA streams with a header are followed by the exact decoder and three linear neurons (`src/tracks.rs`, `src/follow.rs`).
- **Libraries of small games** (NES, SNES, Game Boy, Mega Drive..., plain or in zips): `folder` puts them in one archive, similar games
  side by side in long blocks (`src/solid.rs`, record 23). Bit-plane tiles (NES, SNES, Game Boy), SNES `BRR` sound and `RNC` streams
  have their own models there. **`native-neuro extract-all <archive> <folder>`** restores all of them.
- **`.zip`, `.gcz` and GameCube `.rvz` inputs** are opened in place. The archive holds the inner game, not its wrapper.
- **`native-neuro folder <games> <archives> [threads]`** packs a whole folder and its subfolders, groups similar games and resumes. Sources are only read.
- **GameCube LZ formats** without a signature (Okumura LZSS, Mario Party archives, PRS) are unpacked and rebuilt byte for byte (`src/disc_lz.rs`).
- 0.26 reads `GC12` and earlier. It refuses `GC13`, written only by the 0.24 test version. See the [release notes](docs/RELEASE-NOTES-0.26.0.md).

## Tests of 0.26

Measured on a small PC (Intel N100, 4 cores, 7.7 GB of RAM, Windows 11), games read from a network disk, one run per game. Every game of
this table was extracted and compared with the original: identical. The figures come from successive builds of 0.26; "before" is an
earlier one.

| Game or folder | Original (MB) | Before (MB) | **0.26 (MB)** | Saved | Compression | Extraction |
|---|---:|---:|---:|---:|---:|---:|
| 3 537 NES games, one archive | 723.9 | – | **124.6** | 82.8 % | 284 s | – |
| 948 SNES games, one archive, and 6 alone | 1547.6 | – | **695.8** | 55.0 % | 1254 s | – |
| Mario Party - Island Tour (3DS) | 536.9 | 183.7 | **170.8** | 68.2 % | 225.0 s | 83.9 s |
| Zelda - A Link Between Worlds (3DS) | 1073.7 | 474.1 | **397.1** | 63.0 % | 598.8 s | 276.9 s |
| Mario Party 4 (GameCube) | 607.3 | 229.1 | **223.0** | 63.3 % | 296.3 s | 111.0 s |
| Mario & Luigi - Paper Jam (3DS) | 536.9 | 348.9 | **281.4** | 47.6 % | 404.8 s | to be redone |
| Perfect Dark (N64) | 33.6 | 24.9 | **24.3** | 27.6 % | 41.6 s | 16.9 s |
| Kirby Air Ride (GameCube) | 676.3 | 510.9 | **510.9** | 24.5 % | 456.9 s | 187.5 s |

Averages over a library, games taken at regular intervals: 39.1 % saved on 54 N64 games, 59.9 % on 48 DS games. These are not the best
cases only: sound and video already compressed with loss hardly shrink. All measurements, with their limits, are in the
[release notes](docs/RELEASE-NOTES-0.26.0.md).

The 135 unit tests run with and without SIMD on Windows, Linux and macOS in the GitHub workflow (`.github/workflows/ci.yml`).

## 100% Pure-Integer Neural Engine (`GC12` / `ncm`) in 0.23

- **1-click automatic mode**: `native-neuro <game1> [game2 ...]` (or default mode in Windows Launcher & Android APK) automatically detects and bijectively unpacks embedded `Yaz0`, `LZ11`/`CPRS`, `LZ10`, `zlib`/`DEFLATE`, GameCube `LFG`, and `THP` MJPEG streams, globally deduplicates them, and re-compresses everything with **100% pure-integer Neural Context Mixing (`src/ncm.rs`, Record 19 / Record 20)** — zero LZ77, zero static weight tables, 100% SHA-256 bit-exact across AVX2 / ARM NEON / WASM SIMD128 / scalar (`GCNC_SCALAR=1`).
- **Belady exact eviction + disk-offset-sorted restore** (`src/collection.rs`, `src/reader.rs`): eliminates cache thrashing and random disk seeks on large multi-game archives while keeping `100%` backward compatibility with `GCA1..GCA9`, `GC10`, `GC11`, `GCI9`, `GCNC v8/v9`, and `GCR1`.

## Cross-platform & core improvements in 0.15

- **Bit-exact SIMD across architectures**: added ARM NEON (`aarch64`) and WebAssembly `simd128`
  paths alongside `x86_64` AVX2 in `src/model.rs`, all strictly bit-identical to scalar (`GCNC_SCALAR=1`).
- **Universal generic engine upgrade (`Record 10` — `LzRange` + 2–4 MiB dedup-preserving super-blocks)**:
  - **From-scratch pure-integer `LzRange` (`src/lzrange.rs`)**: 12-state context machine, 4 repeat distances (`rep0..rep3`) + `short-rep`, matched-literal binary range coding (`~22 KiB` L1-resident tables, `~100+ MB/s` per-core decode), quarter-bit match pricing, 3-byte & 4-byte hash chains with 1-step lazy matching, and `<1 ms` early-bailout on encrypted/incompressible blobs. Works on **any** game or binary across PC, Switch, PS1/PS2/PSP, 3DS, GC, Wii, NDS and Android.
  - **Cross-architecture universal pre-filters (`src/asset_filter.rs`)**: bijective PPC `BL`, ARM32 `BL`, **ARM64 `BL`**, **XZ/7-Zip `x86/x64 BCJ`**, and Stride-2/4/8 delta/split.
  - **Dedup-preserving super-block coalescing (`src/collection.rs`)**: keeps all `>= 16 KiB` duplicated chunks isolated (preserving 100% of intra-game & cross-game deduplication), while absorbing tiny alignment padding and coalescing consecutive unique compressible assets into **2–4 MiB** desktop (**512 KiB** compact/32-bit/Android) super-blocks for full sliding-window LZ sharing.
- **GameCube, 3DS, Wii, CIA & NDS upgrades (`GCA4`)**:
  - **Record 7 (GameCube LFG junk)**: 32 KiB LFG blocks compressed to 69 bytes (475:1 lossless, restricted to real GC discs via `is_gc`).
  - **Record 9 (Globally deduplicated Yaz0 `.szs` & LZ11/`CPRS`)**: unpacks Yaz0 (up to 8 MiB / 12 MiB raw) and Nintendo/SEGA LZ11/`CPRS` (auto-detected VRAM-safe `dist >= 2`), deduplicates raw FastCDC chunks globally with an exact fixed-point net-size gate (zero regressions), and reconstructs via an $O(1)$ `min_pos` oldest-match fast-path.
  - **THP 16-frame GOPs & GameCube DSP-ADPCM (Record 6)**: halves THP I-frame overhead and unlocks periodic DSP-ADPCM on GameCube audio.
  - **Fast uniform runs & restore cache**: 1 MiB uniform-run coalescing with constant-time 1 MiB all-zero SHA-256 fast-path, 32 MiB desktop streaming windows, and bounded LRU + per-batch record deduplication in `Index::restore`.
  - `GCA4` binds its magic to `SHA256(b"GCA4" || directory)` and is emitted when Record 7, 8, 9 or 10 occurs.
  - **Verified benchmark (16 real games, 15.48 GB)**: **+527.19 MB saved vs 0.14** (+14.48% smaller across 14 3DS/CIA/GC/NDS titles, 16/16 positive wins — *Melee* +353.6 MB, *Sunshine* +100.4 MB, *SM3DL* +26.2 MB, *Luigi's Mansion 2* +13.3 MB, *Super Monkey Ball 3D* +10.4 MB, *Crazy Taxi* +4.6 MB, *Mario Kart DS* +3.0 MB / +15.7%, *Family Tennis 3D* +14.0%, *Okiraku Bowling* +12.5%), **-37.2% faster total decompression** (`255.9 s -> 160.7 s`), and **1.5×–3.1× faster** 3DS multi-game libraries (84.0%–87.7% space saved).
- **Portable I/O & streaming metadata**: `FileMap::scan_file` parses GameCube FST, 3DS NCSD/NCCH/CIA
  and Nintendo DS (`.nds`) NitroFS headers via `Seek`/`Read` so `compact`, Android, 32-bit and >1.5 GiB
  images retain full asset classification without loading the whole file into RAM.
- **Zero per-record allocations & parallel GCR1**: per-worker reusable `mix::Workspace` buffers (with dirty-row resets for pilots), zero-allocation in-place stride scoring, lazy-matching `lz_hybrid` + `TRANSFORM_PPC_LZ`, $O(1)$ configurable LRU cache with clean thread shutdown in `Reader`, and parallel per-sector SHA-256 + per-row GF(256) parity in `GCR1`.
- **Extended C ABI (`include/gcnc.h`) & CLI JSON**: adds `gcnc_version`, `gcnc_last_error`,
  `gcnc_open_with_cache`, `gcnc_open_utf16`, `gcnc_open_fd`, `gcnc_game_count`, `gcnc_game_name`,
  `gcnc_verify`, plus `native-neuro list --json <archive>` and static library (`staticlib`) output.
- **Android 15/16 16 KiB compliance & JNI**: `-Wl,-z,max-page-size=16384` + `zipalign -P 16` +
  `extractNativeLibs="false"`, reusable JNI read scratch buffer, `lastError` / `metaSize` / `listJson`
  / `verify` / `transformNamed`, and cross-OS builder `tools/build_android.py`.
- **Bug fixes**: fixed `GCA3`/`GCA4` handling in `windows/Launcher.cs`, bare relative output filenames in CLI,
  non-Windows `gcnc-pilot` naming in `src/gpu.rs`, PowerShell 5.1 compatibility in `android/apk.ps1`, and `Disc.java` metadata/cache leaks.
- 100% backward compatible with `GCA1`, `GCA2`, `GCA3`, `GCA4`, `GCI9`, `GCNC v8/v9` and `GCR1`.

## 3DS prediction in 0.14

GCA3 is emitted only if a new record occurs. It binds the four-byte magic
to the directory digest as SHA256(magic || directory). All offsets, lengths,
record hashes and GCR1 recovery semantics remain unchanged. Version 0.14
reads GCA1, GCA2 and GCA3. Use hybrid for a 0.13 destination.

Record 6 stores a phase byte (0 to 7) followed by a range-coded stream.
At that phase of each group of eight bytes a sparse logistic model predicts
the eight header bits using a shared prefix and the previous header. Elsewhere
a separate four-bit tree learns high and low nibbles in sequence, conditioned
on the preceding nibble. A partial group needs no padding. Record 1 now also
accepts profile 2, using the previous byte, the byte eight positions back,
a four-lane prefix and a shared bias. Weights start from zero per record.
Detection and pilot encodes occur only during compression. Heuristics can
choose a suboptimal profile on unseen files. Integrated checks still compare
the complete decoded image against the source before committing an archive.

## Neural performance in 0.13

The signed sigmoid table uses 4097 entries of 16 bits. Prediction uses an
8-bit path and the same integer gradient rounding as 0.12. Five pinned
SHA-256 test vectors cover the sparse neural profiles. The range coder
retains its original interval arithmetic. Indexed restores schedule dense
blocks first and reorder decoded records before writing them. Batches target
32 MiB of raw records on 64-bit Windows and 2 MiB on Android or 32-bit
Windows. A larger single record runs alone. These limits exclude model
workspaces, input buffers and metadata.

For direct reads on Windows, run Python matching the DLL architecture with
tools/direct_reads.py, followed by the DLL, archive and original image paths.

## Optional recovery

Generate the separate recovery file while the archive is healthy. Keep it
on another device. Repair always writes to a new path.

```powershell
./native-neuro protect game.gcnc game.gcr
./native-neuro repair damaged.gcnc game.gcr recovered.gcnc
./native-neuro verify recovered.gcnc TRUSTED_ORIGINAL_ARCHIVE_SHA256
```

GCR1 covers the entire archive including its directory. Each 16 MiB tile
has R = ceil(tile length / 1 MiB) interleaved rows. Sector i (16 KiB)
belongs to row i mod R. The P and Q parity sectors sum data with weights
1 and 2^floor(i/R) in GF(256), polynomial 0x11d. Tail padding is zero.
SHA-256 of each actual sector identifies up to two erasures per row for
correction. Keep independent backups. Checksums do not authenticate files.
Keep a separate recovery file for each distinct archive.

Run tools/recovery_bench.py with Python 3.11+, old and new x64 CLI paths,
the x86 CLI path and game paths. Timings include process startup and checks.

## Integrity and compatibility

Use trusted inputs. Keep independent originals and a trusted SHA-256 reference.
Compression now reopens the encoded stream for full decoding and compares the
decoded bytes to the source before committing the archive. File restoration
reads back the temporary output before publication. Verify all images without
writing restored copies using the following command.

```powershell
./native-neuro verify game.gcnc [expected_archive_sha256]
```

The optional argument is the actual 64-digit hash. Each image digest is printed
separately. Checksums do not repair lost records or authenticate the publisher.
Versions before 0.14 cannot decode GCA3. Keep a working reader with backups.

## New profiles and interfaces

```powershell
./native-neuro auto game.iso game.gcnc 8
./native-neuro compact game.3ds small.gcnc 4
./native-neuro latency game.gcnc
```

Auto evaluates a byte prediction gate, sparse adaptive models and an integer
dense mixer on selected records. Compact uses 8 MiB input windows on all targets.
Auto also uses these windows on 32-bit systems and above 1536 MiB. Matching names,
modes and framing are needed to compare encoded bytes. The archive embeds decoder
choices. Collection mode uses finer content-defined boundaries for resynchronization.
GCA2 retains the GCA1 directory layout, adds records 4 (byte predictor) and 5
(dense linear heads), and does not rely on external weights. The C ABI in
windows/gcnc.h reads GCA1, GCA2 and GCA3. Serialize operations per handle. The launcher
uses verified on-disk copies with a 14-day last-use policy. It does not mount a drive.
Android exposes a read-only proxy to compatible URI consumers.

## Build from the repository root

Use Rust with the targets installed, PowerShell 7, Windows MSVC build tools,
Android SDK 35, NDK 29 and JDK 21. Android scripts expect the local SDK under
LOCALAPPDATA or a custom -Sdk parameter. Building the APK creates a private local
signing key under LOCALAPPDATA/GCNC/signing. Back it up privately if distributing
future updates. The instrumentation build is for an isolated emulator only.

```powershell
cargo test --release --locked
cargo build --release --locked
./windows/gui.ps1
./android/native.ps1
./android/apk.ps1
```

For Windows cross builds use cargo build --release --locked --target followed by
x86_64-pc-windows-msvc, i686-pc-windows-msvc or aarch64-pc-windows-msvc.
The release builds use static CRT via -C target-feature=+crt-static.
Use tools/cuda.ps1 with the matching NVIDIA CUDA toolchain to build the optional
x64 pilot helper alongside the CLI. Its default target is SM 89. The cuda command
offloads integer online training and range-length prediction for byte pilot samples.
Set GCNC_AUDIT_GPU=1 to compare every score with Rust. Normal auto never needs CUDA.
Set GCNC_SCALAR=1 to bypass the mixer's AVX2 path.

The following section describes the retained GCA1 reader. Starting with 0.11,
the library command writes GCA2 (or GCA3 since 0.14) and the hybrid command still writes GCA1.

## Indexed archives and shared collections

```powershell
./native-neuro hybrid game.iso game.gcnc 14
./native-neuro library collection.gcnc 14 game.iso another.3ds
./native-neuro list collection.gcnc
./native-neuro extract collection.gcnc restored.3ds 1 14
./native-neuro read collection.gcnc slice.bin 1048576 65536 14 1
```

GCA1 uses the disc file table or readable 3DS ExeFS and RomFS metadata to partition
images. A sparse logistic predictor learns online with optional lags of 4, 8 or 16 bytes.
THP groups contain up to eight video frames with their interleaved residual bytes.
Game IDs are zero-based. Only the original base names are stored. No external pool is required.
The encoder loads one entire input at a time. Individual ranges reconstruct only intersecting records.
A shared record damaged in storage may affect more than one game. Keep backups.

The directory contains game names, ordered record IDs, packed and original sizes
and SHA-256 digests of both forms. The footer stores its byte count and SHA-256.
References are deduplicated by original length and SHA-256. A digest is not a signature.
The commands use temporary files and refuse to overwrite existing outputs.
The four-byte GCA1 magic precedes the payloads. IDs and lengths are little-endian u32
except for the directory length, which is u64. The reader limits directories to 256 MiB.

From the repo root, after building, use Python 3.11+ on Windows to reproduce measurements.

```powershell
python tools/compare.py target/release/native-neuro.exe hybrid game.iso another.3ds
python tools/compare.py target/release/native-neuro.exe library game.iso another.3ds
python tools/compare.py target/release/native-neuro.exe play game.iso another.3ds
```

The test uses temporary files, verifies each full SHA-256, then checks fifteen 64 KiB reads.
Only pass images of at least 64 KiB. No game files or GPU traces are distributed.


## Quick start

```powershell
cargo build --release --locked
cargo test --release --locked
cd target/release
./native-neuro compress game.iso dense.gcnc 256 14
./native-neuro play game.3ds indexed.gcnc 32 14
./native-neuro read indexed.gcnc segment.bin 1048576 65536 14
./native-neuro decompress dense.gcnc restored.iso 14
./native-neuro bench game.iso 256 14
./native-neuro inspect game.iso
```

Both modes accept either platform. Supply a new destination. The input is never removed.
`read` extracts a byte range to a file. An emulator would need a separate adapter.
`bench` checks the dense inner codec in RAM. Its throughput uses binary MiB.
`inspect` remains GameCube-specific. CPU decoding works without CUDA or external weights.
Rust dependencies are pinned in Cargo.lock. SHA-256 and temporary file creation use sha2 and tempfile.

## Changes in v9

- `compress` favors whole-disc GameCube processing up to 1536 MiB. Larger inputs use
  32 MiB frames. `play` uses independent 512 KiB frames and 32 KiB chunks.
  Both accept optional chunk KiB, threads and frame MiB in that order. Smaller frames
  reduce random-read work, limit memory and restrict cross-file deduplication and THP detection.
- The dense encoder uses integer online logistic heads with a trial on up to 2048 bytes
  for large chunks. The trial compares alternate context pooling or the original MLP.
  Selected modes are stored explicitly. Raw storage remains available at chunk and frame level.
- 3DS NCSD/NCCH magic at offset 0x100 enables a reversible ARM A32 branch transform
  and a 16-byte lane split for texture-like blocks. This is heuristic, with no decryption.
- `play` uses a separate integer logistic neuron with three sparse features and online
  updates for the bit prefix, preceding byte and a hashed pair. No hidden layer.
- Identical stripe boundaries for one and many workers. Tests cover scalar versus
  native predictions. Cross-architecture interoperability still needs hardware validation.
- GCI9 starts with magic, original length and frame span (little-endian u64). Each
  80-byte entry holds offset, packed length (u64), packed SHA-256 and decoded SHA-256.
  A SHA-256 of header and entries follows. Equal lengths indicate stored bytes.
  Other entries contain GCNC version 9 frames with a legacy FNV-1a check.
  A range read verifies the directory and touched frames. A full decode verifies all.
  Checksums detect accidental corruption. They do not authenticate the producer or repair data.
  Use trusted archives and retain backups.
- Optional [CUDA replay](tools/replay.cu) tests the online linear heads independently.
  From a CUDA developer prompt run the following with a local input and a fresh trace path.
  Traces contain input-derived data and should stay private.

```powershell
$env:GCNC_SAMPLE="game.iso"
$env:GCNC_TRACE="target/local-trace.bin"
cargo test --release --locked export_gpu_trace -- --ignored
nvcc -O3 -arch=sm_89 tools/replay.cu -o target/replay.exe
./target/replay.exe $env:GCNC_TRACE
```

The GPU test checks every pre-calibration probability against Rust. It excludes
context extraction, range coding and file I/O. It is not a GPU decoder.

## Historical v0.8 benchmarks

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

## License

MIT — see [LICENSE](LICENSE).
