"""Compare two GCNC profiles on local images, in alternating order."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def timed(*cmd):
    start = perf_counter()
    subprocess.run(list(map(str, cmd)), check=True, stdout=subprocess.DEVNULL)
    return perf_counter() - start

p = argparse.ArgumentParser()
p.add_argument("exe", type=Path)
p.add_argument("files", nargs="+", type=Path)
p.add_argument("--threads", type=int, default=8)
p.add_argument("--runs", type=int, default=3)
profiles = p.add_mutually_exclusive_group()
profiles.add_argument("--archive", action="store_true")
profiles.add_argument("--vision", action="store_true")
profiles.add_argument("--motion", action="store_true")
profiles.add_argument("--motion2", action="store_true")
profiles.add_argument("--motion3", action="store_true")
profiles.add_argument("--assets", action="store_true")
args = p.parse_args()
modes = ["archive", "expert"] if args.archive else ["expert", "neural"]
reference = list(map(digest, args.files))
if args.vision:
    modes = ["vision", "archive"]
if args.motion:
    modes = ["motion", "vision"]
if args.motion2:
    modes = ["motion2", "motion"]
if args.motion3:
    modes = ["motion3", "motion2"]
if args.assets:
    modes = ["assets","motion3"]
hashes = {}
for run in range(args.runs):
    sizes = {}
    for mode in (modes if run % 2 == 0 else modes[::-1]):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "game.gcnc"
            enc = timed(args.exe.resolve(), mode, archive, args.threads, *args.files)
            sizes[mode] = archive.stat().st_size
            sha = digest(archive)
            if hashes.setdefault(mode, sha) != sha:
                raise RuntimeError("archive changed between runs")
            dec = 0
            for i, expected in enumerate(reference):
                out = Path(tmp) / "decoded"
                dec += timed(args.exe.resolve(), "extract", archive, out, i, args.threads)
                if digest(out) != expected:
                    raise RuntimeError("restored image mismatch")
                out.unlink()
            print(json.dumps(dict(run=run, mode=mode, size=sizes[mode], sha256=sha,
                                  encode_s=enc, decode_s=dec)), flush=True)
    if sizes[modes[0]] > sizes[modes[1]]:
        raise RuntimeError("size regression")



