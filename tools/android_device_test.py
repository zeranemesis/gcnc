#!/usr/bin/env python3
"""Run full on-device ARM64 NEON + JNI + 16 KiB APK + PC<->Android determinism tests over ADB."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python tools/android_device_test.py <adb-serial>")
    serial = sys.argv[1]
    repo = Path(__file__).resolve().parent.parent
    adb = Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk" / "platform-tools" / ("adb.exe" if os.name == "nt" else "adb")
    if not adb.exists():
        adb = Path("adb")

    def a(*args: str, check: bool = True) -> str:
        return run([str(adb), "-s", serial, *args], check=check).stdout.strip()

    info = a("shell", "echo model=$(getprop ro.product.model) abi=$(getprop ro.product.cpu.abi) android=$(getprop ro.build.version.release) sdk=$(getprop ro.build.version.sdk) pagesize=$(getconf PAGESIZE)")
    print(f"[android_test] Device: {info}")

    pc_x64 = repo / "target" / "x86_64-pc-windows-msvc" / "release" / "native-neuro.exe"
    android_bin = repo / "target" / "aarch64-linux-android" / "release" / "gcnc"
    qa_apk = repo / "target" / "android-qa" / "gcnc.apk"
    assert pc_x64.exists() and android_bin.exists() and qa_apk.exists()

    with tempfile.TemporaryDirectory(prefix="gcnc_phone_") as td:
        root = Path(td)
        # Create synthetic 3DS fixture (exercises GCA3 DSP + dense/sparse + compact)
        raw = root / "image"
        size = 512 * 1024 + 137
        buf = bytearray(size)
        for i in range(0, size, 8):
            v = (i * 47 ^ (i >> 4)) & 0x33
            buf[i] = 0x29
            if i + 7 < size:
                buf[i + 1 : i + 8] = bytes([v | 0xC0, v, v ^ 0x15, v | 0x80, v, v ^ 0x2A, v])
        buf[256:260] = b"NCSD"
        raw.write_bytes(buf)

        pc_arc = root / "windows.gcnc"
        pc_gcr = root / "windows.gcr"
        run([str(pc_x64), "compact", str(raw), str(pc_arc), "4"])
        run([str(pc_x64), "protect", str(pc_arc), str(pc_gcr)])
        pc_sha = sha256(pc_arc)
        raw_sha = sha256(raw)

        # 1. Native ARM64 CLI test on phone: NEON vs GCNC_SCALAR=1 + PC bit-exact match
        work = "/data/local/tmp/gcnc_test"
        a("shell", f"rm -rf {work} && mkdir -p {work}")
        a("push", str(android_bin), f"{work}/gcnc")
        a("push", str(raw), f"{work}/image")
        a("push", str(pc_arc), f"{work}/windows.gcnc")
        a("push", str(pc_gcr), f"{work}/windows.gcr")
        a("shell", f"chmod 755 {work}/gcnc")

        # Verify PC archive on real ARM64 (both NEON and GCNC_SCALAR=1)
        out_neon = a("shell", f"{work}/gcnc verify {work}/windows.gcnc {pc_sha}")
        assert raw_sha in out_neon, f"NEON verify mismatch: {out_neon}"
        out_scalar = a("shell", f"GCNC_SCALAR=1 {work}/gcnc verify {work}/windows.gcnc {pc_sha}")
        assert raw_sha in out_scalar, f"Scalar verify mismatch: {out_scalar}"

        # Compress on ARM64 with NEON and with GCNC_SCALAR=1 -> must match PC x64 bit-for-bit!
        a("shell", f"{work}/gcnc compact {work}/image {work}/arm_neon.gcnc 4")
        a("shell", f"GCNC_SCALAR=1 {work}/gcnc compact {work}/image {work}/arm_scalar.gcnc 1")
        a("pull", f"{work}/arm_neon.gcnc", str(root / "arm_neon.gcnc"))
        a("pull", f"{work}/arm_scalar.gcnc", str(root / "arm_scalar.gcnc"))
        assert sha256(root / "arm_neon.gcnc") == pc_sha, "ARM64 NEON != PC x64!"
        assert sha256(root / "arm_scalar.gcnc") == pc_sha, "ARM64 scalar != PC x64!"

        # Dense neural bench on ARM64 (exercises NEON dot8/update8 vs scalar!)
        out_dense_neon = a("shell", f"{work}/gcnc compress {work}/image {work}/dense_neon.gcnc 64 4")
        out_dense_scalar = a("shell", f"GCNC_SCALAR=1 {work}/gcnc compress {work}/image {work}/dense_scalar.gcnc 64 1")
        a("pull", f"{work}/dense_neon.gcnc", str(root / "dense_neon.gcnc"))
        a("pull", f"{work}/dense_scalar.gcnc", str(root / "dense_scalar.gcnc"))
        assert sha256(root / "dense_neon.gcnc") == sha256(root / "dense_scalar.gcnc"), "Dense ARM64 NEON != scalar!"
        print(f"[android_test] ARM64 NEON == ARM64 scalar == PC x64 BIT-EXACT PASSED!")
        print(f"[android_test] Dense NEON:   {out_dense_neon.splitlines()[-1]}")
        print(f"[android_test] Dense scalar: {out_dense_scalar.splitlines()[-1]}")

        # 2. Install 16 KiB-aligned QA APK & run full JNI + Disc ContentProvider + GCR1 instrumentation test
        a("install", "-r", str(qa_apk))
        a("shell", "run-as org.gcnc mkdir -p files")
        a("shell", f"cat {work}/windows.gcnc | run-as org.gcnc sh -c 'cat > files/windows.gcnc'")
        a("shell", f"cat {work}/windows.gcr | run-as org.gcnc sh -c 'cat > files/windows.gcr'")
        inst = a("shell", "am instrument -w org.gcnc/.Check")
        print(f"[android_test] Instrumentation output:\n{inst}")
        assert "OK size" in inst and "proxy ranges 32" in inst, f"Instrumentation failed: {inst}"

        # Pull Android JNI packed archive and verify bit-for-bit equality with PC x64
        a("shell", f"run-as org.gcnc cat files/android.gcnc > {work}/jni_android.gcnc")
        a("pull", f"{work}/jni_android.gcnc", str(root / "jni_android.gcnc"))
        assert sha256(root / "jni_android.gcnc") == pc_sha, "Android JNI compact != PC x64!"
        print("[android_test] Android 16 KiB APK + JNI + Disc Proxy + GCR1 + PC<->Phone bit-exact PASSED!")

        # Clean up temp dir on device
        a("shell", f"rm -rf {work}")


if __name__ == "__main__":
    main()
