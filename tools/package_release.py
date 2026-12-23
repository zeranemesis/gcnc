"""Package Native Neuro release artifacts (Windows folder + ZIP, Android APK, Sources ZIP, SHA256)."""
from __future__ import annotations

import hashlib
import re
import shutil
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO.parent
_cargo_toml = (REPO / "Cargo.toml").read_text(encoding="utf-8")
_m = re.search(r'^version\s*=\s*"([^"]+)"', _cargo_toml, re.MULTILINE)
assert _m, "Could not detect version in Cargo.toml"
VERSION = _m.group(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().upper()


def zip_dir(src_dir: Path, dst_zip: Path, prefix: str = "") -> None:
    if dst_zip.exists():
        dst_zip.unlink()
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(src_dir).as_posix()
                arcname = f"{prefix}/{rel}" if prefix else rel
                zf.write(p, arcname)


def build_windows_bundle() -> tuple[Path, Path]:
    win_dir = OUT_ROOT / f"NativeNeuro-{VERSION}-Windows"
    if win_dir.exists():
        shutil.rmtree(win_dir)
    for arch in ("x64", "x86", "arm64"):
        (win_dir / arch).mkdir(parents=True, exist_ok=True)

    bins = {
        "x64": REPO / "target" / "x86_64-pc-windows-msvc" / "release",
        "x86": REPO / "target" / "i686-pc-windows-msvc" / "release",
        "arm64": REPO / "target" / "aarch64-pc-windows-msvc" / "release",
    }
    for arch, bdir in bins.items():
        shutil.copy2(bdir / "native-neuro.exe", win_dir / arch / "native-neuro.exe")
        shutil.copy2(bdir / "gcnc_core.dll", win_dir / arch / "gcnc_core.dll")

    # Copy optional CUDA pilot if present from 0.14 or local build
    for pilot_cand in (
        REPO / "target" / "x86_64-pc-windows-msvc" / "release" / "gcnc-pilot.exe",
        OUT_ROOT / "GCNC-0.14.0-Windows" / "x64" / "gcnc-pilot.exe",
    ):
        if pilot_cand.exists():
            shutil.copy2(pilot_cand, win_dir / "x64" / "gcnc-pilot.exe")
            break

    shutil.copy2(REPO / "target" / "NativeNeuro-Windows.exe", win_dir / "NativeNeuro-Windows.exe")
    shutil.copy2(REPO / "include" / "gcnc.h", win_dir / "gcnc.h")
    shutil.copy2(REPO / "README.md", win_dir / "README.md")
    shutil.copy2(REPO / "LICENSE", win_dir / "LICENSE")
    for doc_name in ("GUIDE-FR.md", "RESULTATS.html", f"RELEASE-NOTES-{VERSION}.md"):
        cand = REPO / "docs" / doc_name
        if cand.exists():
            shutil.copy2(cand, win_dir / doc_name)
    shutil.copy2(REPO / "windows" / "Test-PC.cmd", win_dir / "Test-PC.cmd")

    test_arc = OUT_ROOT / "GCNC-0.14.0-Windows" / "test.gcnc"
    if test_arc.exists():
        shutil.copy2(test_arc, win_dir / "test.gcnc")
        (win_dir / "test.gcnc.sha256").write_text(
            f"{sha256_file(win_dir / 'test.gcnc')}  test.gcnc\n", encoding="utf-8"
        )

    # Write inner SHA256.txt for all files inside the Windows folder
    lines = []
    for p in sorted(win_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256.txt":
            rel = p.relative_to(win_dir).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    (win_dir / "SHA256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    win_zip = OUT_ROOT / f"NativeNeuro-{VERSION}-Windows.zip"
    zip_dir(win_dir, win_zip, prefix=f"NativeNeuro-{VERSION}-Windows")
    return win_dir, win_zip


def build_sources_zip() -> Path:
    import os

    src_zip = OUT_ROOT / f"NativeNeuro-{VERSION}-Sources.zip"
    if src_zip.exists():
        src_zip.unlink()
    exclude_dirs = {"target", ".git", "__pycache__", ".venv"}
    with zipfile.ZipFile(src_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for dirpath, dirnames, filenames in os.walk(REPO):
            dirnames[:] = sorted(d for d in dirnames if d not in exclude_dirs)
            for fname in sorted(filenames):
                p = Path(dirpath) / fname
                if p.suffix in {".pyc", ".tmp", ".log"}:
                    continue
                arcname = f"gcnc-{VERSION}/" + p.relative_to(REPO).as_posix()
                zf.write(p, arcname)
    return src_zip


def build_android_apk() -> Path:
    src_apk = REPO / "target" / "android-release" / "gcnc.apk"
    dst_apk = OUT_ROOT / f"NativeNeuro-{VERSION}-Android.apk"
    shutil.copy2(src_apk, dst_apk)
    return dst_apk


def main() -> None:
    win_dir, win_zip = build_windows_bundle()
    apk = build_android_apk()
    src_zip = build_sources_zip()

    manifest_entries = [apk, src_zip, win_zip]
    sha_txt = OUT_ROOT / f"SHA256-NativeNeuro-{VERSION}.txt"
    lines = [f"{sha256_file(p)}  {p.name}" for p in manifest_entries]
    sha_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[package] Windows dir : {win_dir}")
    for p in manifest_entries:
        print(f"[package] {p.name:<28} {p.stat().st_size:>10,} B  SHA256={sha256_file(p)}")
    print(f"[package] Manifest    : {sha_txt}")


if __name__ == "__main__":
    main()
