#!/usr/bin/env python3
"""Verify cross-architecture determinism (x86 32-bit vs x64 64-bit, 1 vs 8 threads) and 7-target artifacts."""
from __future__ import annotations

import hashlib
import struct
import subprocess
import tempfile
from pathlib import Path

from build_android import check_elf_16k_alignment


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def run(cmd: list[str], cwd: Path | None = None) -> str:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
    return p.stdout


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    x64 = repo / "target" / "x86_64-pc-windows-msvc" / "release" / "native-neuro.exe"
    x86 = repo / "target" / "i686-pc-windows-msvc" / "release" / "native-neuro.exe"
    arm64 = repo / "target" / "aarch64-pc-windows-msvc" / "release" / "native-neuro.exe"

    # 1. Verify all 7 cross-compiled targets exist (3 Windows + 4 Android)
    for exe in (x64, x86, arm64):
        assert exe.exists(), f"Missing Windows binary: {exe}"
        dll = exe.with_name("gcnc_core.dll")
        assert dll.exists(), f"Missing Windows DLL: {dll}"
        print(f"[cross_arch] OK Windows: {exe.relative_to(repo)} ({exe.stat().st_size} B)")

    for abi, check_16k in (
        ("arm64-v8a", True),
        ("armeabi-v7a", False),
        ("x86_64", True),
        ("x86", False),
    ):
        so = repo / "target" / "apk" / "lib" / abi / "libgcnc_core.so"
        assert so.exists(), f"Missing Android library: {so}"
        if check_16k:
            check_elf_16k_alignment(so)
        print(f"[cross_arch] OK Android {abi}: {so.stat().st_size} B" + (" (16 KiB ELF OK)" if check_16k else ""))

    # 2. Cross-architecture determinism (x86 1-thread vs x64 8-threads) on >8 MiB streamed 3DS image
    with tempfile.TemporaryDirectory(prefix="gcnc_xarch_") as td:
        root = Path(td)
        big_3ds = root / "streamed_9mib.3ds"
        size = 9 * 1024 * 1024 + 137
        buf = bytearray(size)
        for i in range(0, size, 8):
            v = (i * 37 >> 6) & 0x33
            buf[i] = 0x29
            if i + 7 < size:
                buf[i + 1 : i + 8] = bytes([v | 0xC0, v, v ^ 0x15, v | 0x80, v, v ^ 0x2A, v])
        buf[256:260] = b"NCSD"
        big_3ds.write_bytes(buf)

        arc_x86 = root / "compact_x86.gcnc"
        arc_x64 = root / "compact_x64.gcnc"
        run([str(x86), "compact", str(big_3ds), str(arc_x86), "1"])
        run([str(x64), "compact", str(big_3ds), str(arc_x64), "8"])
        assert sha256(arc_x86) == sha256(arc_x64), "32-bit x86 (1t) vs 64-bit x64 (8t) archive mismatch!"
        assert arc_x86.read_bytes()[:4] in (b"GCA3", b"GCA4")

        # Cross-verify and cross-restore
        run([str(x64), "verify", str(arc_x86), sha256(arc_x86)])
        run([str(x86), "verify", str(arc_x64), sha256(arc_x64)])

        restored = root / "restored.3ds"
        run([str(x86), "decompress", str(arc_x64), str(restored), "2"])
        assert sha256(restored) == sha256(big_3ds)
        print("[cross_arch] Streamed 9 MiB GCA3 x86(1t) == x64(8t) bit-exact determinism PASSED!")

        # 3. Cross-architecture determinism for 100% pure-neural GC13 (`ncm`)
        g1 = root / "ncm_jpn.bin"
        g2 = root / "ncm_eur.bin"
        raw1 = bytes(((i * 37 ^ (i >> 5)) & 0x7F) if (i & 3) else ((i >> 2) & 0x1F) for i in range(200_000))
        raw2 = bytearray(raw1)
        for i in range(100_000, len(raw2), 193):
            raw2[i] ^= 0x5A
        g1.write_bytes(raw1)
        g2.write_bytes(raw2)
        ncm_x86 = root / "ncm_x86.gcnc"
        ncm_x64 = root / "ncm_x64.gcnc"
        run([str(x86), "ncm", str(ncm_x86), "1", str(g1), str(g2)])
        run([str(x64), "ncm", str(ncm_x64), "8", str(g1), str(g2)])
        assert ncm_x86.read_bytes()[:4] == b"GC13"
        assert sha256(ncm_x86) == sha256(ncm_x64), "GC13 x86(1t) != x64(8t) mismatch!"
        run([str(x64), "verify", str(ncm_x86), sha256(ncm_x86)])
        run([str(x86), "verify", str(ncm_x64), sha256(ncm_x64)])
        print("[cross_arch] 100% Pure-Neural GC13 x86(1t) == x64(8t) bit-exact determinism PASSED!")


if __name__ == "__main__":
    main()
