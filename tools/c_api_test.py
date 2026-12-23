#!/usr/bin/env python3
"""Cross-platform end-to-end test suite for the Native Neuro CLI and C ABI (Windows/Linux/macOS)."""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def run_cli(exe: Path, args: list[str], cwd: Path | None = None, env_extra: dict[str, str] | None = None, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(
        [str(exe), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if (p.returncode == 0) != expect_ok:
        raise AssertionError(
            f"CLI {args} expected ok={expect_ok}, got rc={p.returncode}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p


def make_synthetic_3ds(size: int = 160_000) -> bytes:
    buf = bytearray(
        ((i * 47 ^ (i >> 4)) & 0x33) | (0xC0 if i % 2 else 0)
        for i in range(size)
    )
    for i in range(0, size, 8):
        buf[i] = 0x29
    buf[256:260] = b"NCSD"
    return bytes(buf)


def make_synthetic_nds(size: int = 96_000) -> bytes:
    buf = bytearray((i * 29 ^ (i >> 5)) & 0xFF for i in range(size))
    struct.pack_into("<H", buf, 0x15C, 0xCF56)  # Nintendo logo CRC16
    struct.pack_into("<I", buf, 0x20, 0x4000)
    struct.pack_into("<I", buf, 0x2C, 0x2000)
    return bytes(buf)


def find_shared_lib(exe: Path) -> Path:
    parent = exe.parent
    for name in ("gcnc_core.dll", "libgcnc_core.so", "libgcnc_core.dylib"):
        cand = parent / name
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not find gcnc_core shared library in {parent}")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python tools/c_api_test.py <path/to/native-neuro[.exe]>")
    exe = Path(sys.argv[1]).resolve()
    lib_path = find_shared_lib(exe)
    print(f"[c_api_test] CLI: {exe}")
    print(f"[c_api_test] LIB: {lib_path}")

    lib = ct.CDLL(str(lib_path))
    lib.gcnc_version.restype = ct.c_char_p
    lib.gcnc_last_error.argtypes = [ct.c_char_p, ct.c_uint32]
    lib.gcnc_last_error.restype = ct.c_int32
    lib.gcnc_open.argtypes = [ct.c_char_p, ct.c_uint32]
    lib.gcnc_open.restype = ct.c_void_p
    lib.gcnc_open_with_cache.argtypes = [ct.c_char_p, ct.c_uint32, ct.c_uint32]
    lib.gcnc_open_with_cache.restype = ct.c_void_p
    lib.gcnc_open_utf16.argtypes = [ct.c_void_p, ct.c_uint32]
    lib.gcnc_open_utf16.restype = ct.c_void_p
    lib.gcnc_open_fd.argtypes = [ct.c_int32, ct.c_uint32]
    lib.gcnc_open_fd.restype = ct.c_void_p
    lib.gcnc_size.argtypes = [ct.c_void_p]
    lib.gcnc_size.restype = ct.c_uint64
    lib.gcnc_read.argtypes = [ct.c_void_p, ct.c_uint64, ct.c_void_p, ct.c_uint32]
    lib.gcnc_read.restype = ct.c_int64
    lib.gcnc_close.argtypes = [ct.c_void_p]
    lib.gcnc_close.restype = None
    lib.gcnc_game_count.argtypes = [ct.c_char_p]
    lib.gcnc_game_count.restype = ct.c_int32
    lib.gcnc_game_name.argtypes = [ct.c_char_p, ct.c_uint32, ct.c_char_p, ct.c_uint32]
    lib.gcnc_game_name.restype = ct.c_int32
    lib.gcnc_verify.argtypes = [ct.c_char_p, ct.c_char_p]
    lib.gcnc_verify.restype = ct.c_int32

    ver = lib.gcnc_version().decode("utf-8")
    assert ver.startswith("0.") and len(ver) >= 5, f"unexpected version {ver}"
    print(f"[c_api_test] gcnc_version = {ver}")

    with tempfile.TemporaryDirectory(prefix="gcnc_test_") as tmpdir:
        root = Path(tmpdir)
        g0 = root / "jeu_é_3ds.3ds"
        g1 = root / "jeu_nds.nds"
        d0 = make_synthetic_3ds()
        d1 = make_synthetic_nds()
        g0.write_bytes(d0)
        g1.write_bytes(d1)

        # 1. Test bare relative output filename in CWD (regression check for parent() == "")
        run_cli(exe, ["auto", g0.name, "bare_out.gcnc", "2"], cwd=root)
        bare_arc = root / "bare_out.gcnc"
        assert bare_arc.exists()
        assert bare_arc.read_bytes()[:4] in (b"GCA3", b"GCA4"), "expected GCA3/GCA4 magic"

        # 2. Test GCNC_SCALAR=1 produces bit-exact identical archive
        run_cli(exe, ["auto", g0.name, "bare_scalar.gcnc", "1"], cwd=root, env_extra={"GCNC_SCALAR": "1"})
        assert sha256(bare_arc) == sha256(root / "bare_scalar.gcnc"), "AVX2 vs scalar mismatch!"

        # 3. Test multi-game GCA3 library + list --json + extract
        lib_arc = root / "bibliothèque_é.gcnc"
        run_cli(exe, ["library", str(lib_arc), "4", str(g0), str(g1)])
        assert lib_arc.read_bytes()[:4] in (b"GCA3", b"GCA4")

        res_json = run_cli(exe, ["list", "--json", str(lib_arc)])
        meta = json.loads(res_json.stdout)
        assert meta["format"] in ("GCA3", "GCA4")
        assert len(meta["games"]) == 2
        assert meta["games"][0]["name"] == g0.name and meta["games"][0]["bytes"] == len(d0)
        assert meta["games"][1]["name"] == g1.name and meta["games"][1]["bytes"] == len(d1)
        print(f"[c_api_test] list --json OK: {meta}")

        # 4. Test GCR1 protect + repair on bare relative path (2 damaged sectors -> OK, 3 -> rejected)
        run_cli(exe, ["protect", lib_arc.name, "lib.gcr"], cwd=root)
        damaged = root / "damaged.gcnc"
        raw_arc = bytearray(lib_arc.read_bytes())
        raw_arc[0] ^= 0xFF
        damaged.write_bytes(raw_arc[:-100])  # sector 0 damaged + tail sector truncated (2 erasures)
        run_cli(exe, ["repair", damaged.name, "lib.gcr", "repaired.gcnc"], cwd=root)
        assert sha256(root / "repaired.gcnc") == sha256(lib_arc)

        too_damaged = root / "too_damaged.gcnc"
        raw_arc[len(raw_arc) // 2] ^= 0x55  # 3rd damaged sector in same row
        too_damaged.write_bytes(raw_arc[:-100])
        run_cli(exe, ["repair", too_damaged.name, "lib.gcr", "should_not_exist.gcnc"], cwd=root, expect_ok=False)
        assert not (root / "should_not_exist.gcnc").exists()
        print("[c_api_test] GCR1 protect/repair (2-sector fix + 3-sector reject) OK")

        # 5. Test C ABI (UTF-8, UTF-16 with non-ASCII path, custom cache, verify, errors)
        utf8_path = str(lib_arc).encode("utf-8")
        assert lib.gcnc_game_count(utf8_path) == 2
        nbuf = ct.create_string_buffer(256)
        assert lib.gcnc_game_name(utf8_path, 0, nbuf, 256) > 0
        assert nbuf.value.decode("utf-8") == g0.name
        assert lib.gcnc_game_name(utf8_path, 1, nbuf, 256) > 0
        assert nbuf.value.decode("utf-8") == g1.name
        assert lib.gcnc_verify(utf8_path, sha256(lib_arc).encode("ascii")) == 0
        assert lib.gcnc_verify(utf8_path, b"0" * 64) == -1
        ebuf = ct.create_string_buffer(256)
        assert lib.gcnc_last_error(ebuf, 256) > 0
        assert "SHA256" in ebuf.value.decode("utf-8")

        utf16_bytes = (str(lib_arc) + "\0").encode("utf-16-le")
        utf16_buf = ct.create_string_buffer(utf16_bytes, len(utf16_bytes))

        handles = [
            (0, d0, lib.gcnc_open(utf8_path, 0)),
            (1, d1, lib.gcnc_open_with_cache(utf8_path, 1, 4 << 20)),
            (0, d0, lib.gcnc_open_utf16(ct.addressof(utf16_buf), 0)),
        ]
        fd_obj = None
        if os.name != "nt":
            fd_obj = lib_arc.open("rb")
            handles.append((1, d1, lib.gcnc_open_fd(fd_obj.fileno(), 1)))
        try:
            rng = random.Random(42)
            for gid, expected, h in handles:
                assert h, f"open failed for game {gid}"
                assert lib.gcnc_size(h) == len(expected)
                for step in range(40):
                    off = step * 2048 if step < 16 else rng.randrange(len(expected))
                    want = min(rng.choice([17, 4096, 32768]), len(expected) - off)
                    dst = ct.create_string_buffer(want)
                    got = lib.gcnc_read(h, off, dst, want)
                    assert got == want, f"read mismatch gid={gid} off={off}: got={got} want={want}"
                    assert dst.raw == expected[off : off + want]
                lib.gcnc_close(h)
        finally:
            if fd_obj is not None:
                fd_obj.close()

        # 6. Verify 100% pure-neural GC13 (`ncm`) CLI + SIMD==scalar parity + C ABI Reader
        ncm_simd = root / "ncm_simd.gcnc"
        ncm_scalar = root / "ncm_scalar.gcnc"
        run_cli(exe, ["ncm", str(ncm_simd), "4", str(g0), str(g1)])
        run_cli(exe, ["ncm", str(ncm_scalar), "1", str(g0), str(g1)], env_extra={"GCNC_SCALAR": "1"})
        assert ncm_simd.read_bytes()[:4] == b"GC13", "expected GC13 magic"
        assert sha256(ncm_simd) == sha256(ncm_scalar), "GC13 SIMD(4t) != GCNC_SCALAR(1t)!"
        assert lib.gcnc_verify(str(ncm_simd).encode("utf-8"), None) == 0
        assert lib.gcnc_game_count(str(ncm_simd).encode("utf-8")) == 2
        for gid, expected in ((0, d0), (1, d1)):
            h = lib.gcnc_open(str(ncm_simd).encode("utf-8"), gid)
            assert h, f"gcnc_open failed on GC13 game {gid}"
            assert lib.gcnc_size(h) == len(expected)
            dst = ct.create_string_buffer(8192)
            assert lib.gcnc_read(h, 4096, dst, 8192) == 8192
            assert dst.raw == expected[4096 : 4096 + 8192]
            lib.gcnc_close(h)

        print("[c_api_test] ALL CLI + C ABI + GCR1 + GC13 NCM + Unicode + Scalar checks PASSED!")


if __name__ == "__main__":
    main()
