#!/usr/bin/env python3
"""Cross-platform Android NDK builder & 16 KiB ELF alignment verifier (Windows/Linux/macOS)."""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path

TARGETS = [
    ("aarch64-linux-android", "arm64-v8a", "aarch64-linux-android", True),
    ("armv7-linux-androideabi", "armeabi-v7a", "armv7a-linux-androideabi", False),
    ("x86_64-linux-android", "x86_64", "x86_64-linux-android", True),
    ("i686-linux-android", "x86", "i686-linux-android", False),
]


def detect_sdk(explicit: str | None) -> Path:
    candidates = [
        explicit,
        os.environ.get("ANDROID_SDK_ROOT"),
        os.environ.get("ANDROID_HOME"),
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk")
        if os.name == "nt"
        else None,
        str(Path.home() / "Library" / "Android" / "sdk"),
        str(Path.home() / "Android" / "Sdk"),
    ]
    for c in candidates:
        if c and Path(c).is_dir():
            return Path(c)
    raise SystemExit("Android SDK not found; pass --sdk or set ANDROID_SDK_ROOT")


def detect_ndk_bin(sdk: Path) -> Path:
    ndk_root = sdk / "ndk"
    versions = sorted([p for p in ndk_root.iterdir() if p.is_dir()], reverse=True)
    if not versions:
        raise SystemExit(f"No NDK found under {ndk_root}")
    prebuilt = versions[0] / "toolchains" / "llvm" / "prebuilt"
    host = platform.system().lower()
    preferred = (
        ["windows-x86_64"]
        if host == "windows"
        else ["darwin-arm64", "darwin-x86_64"]
        if host == "darwin"
        else ["linux-x86_64", "linux-aarch64"]
    )
    for name in preferred:
        p = prebuilt / name / "bin"
        if p.is_dir():
            return p
    for child in prebuilt.iterdir():
        if (child / "bin").is_dir():
            return child / "bin"
    raise SystemExit(f"No LLVM prebuilt toolchain found in {prebuilt}")


def check_elf_16k_alignment(so_path: Path) -> None:
    """Verify every PT_LOAD program header in a 64-bit ELF has p_align >= 16384."""
    data = so_path.read_bytes()
    if data[:4] != b"\x7fELF":
        raise RuntimeError(f"{so_path} is not an ELF binary")
    ei_class = data[4]
    if ei_class != 2:  # Only 64-bit ABIs require 16 KiB PT_LOAD alignment
        return
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    load_count = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        p_type = struct.unpack_from("<I", data, off)[0]
        if p_type == 1:  # PT_LOAD
            p_align = struct.unpack_from("<Q", data, off + 48)[0]
            load_count += 1
            if p_align < 16384:
                raise RuntimeError(
                    f"{so_path}: PT_LOAD[{i}] p_align={p_align} (< 16384)"
                )
    if load_count == 0:
        raise RuntimeError(f"{so_path}: no PT_LOAD segments found")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdk", default=None)
    ap.add_argument("--api", type=int, default=26)
    ap.add_argument("--targets", nargs="*", default=None, help="Filter ABI names")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    sdk = detect_sdk(args.sdk)
    ndk_bin = detect_ndk_bin(sdk)
    suffix = ".cmd" if os.name == "nt" else ""

    for rust_target, abi, prefix, check_16k in TARGETS:
        if args.targets and abi not in args.targets:
            continue
        linker = ndk_bin / f"{prefix}{args.api}-clang{suffix}"
        if not linker.exists():
            raise SystemExit(f"Linker not found: {linker}")
        env = os.environ.copy()
        env[f"CARGO_TARGET_{rust_target.upper().replace('-', '_')}_LINKER"] = str(linker)
        existing_flags = env.get("RUSTFLAGS", "").strip()
        page_flag = "-C link-arg=-Wl,-z,max-page-size=16384"
        env["RUSTFLAGS"] = f"{existing_flags} {page_flag}".strip()

        print(f"[build_android] Building {abi} ({rust_target})...")
        subprocess.run(
            ["cargo", "build", "--locked", "--release", "--lib", "--target", rust_target],
            cwd=repo,
            env=env,
            check=True,
        )
        src_so = repo / "target" / rust_target / "release" / "libgcnc_core.so"
        dst_dir = repo / "target" / "apk" / "lib" / abi
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_so = dst_dir / "libgcnc_core.so"
        shutil.copy2(src_so, dst_so)
        if check_16k:
            check_elf_16k_alignment(dst_so)
            print(f"[build_android] {abi}: 16 KiB ELF alignment OK ({dst_so.stat().st_size} bytes)")
        else:
            print(f"[build_android] {abi}: OK ({dst_so.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
