"""Pick the smaller group archive and verify all members before publishing it."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import subprocess
import os


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("games", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists")
    if len(args.games)<2 or not 1<=args.threads<=256:
        parser.error("provide at least two images and 1 to 256 threads")
    if any(not p.is_file() or p.suffix.lower()=='.zip' for p in args.games):
        parser.error("expected unpacked images")
    def run(*cmd):
        subprocess.run([str(args.exe.resolve()), *map(str, cmd)], check=True)
    reference = [digest(p) for p in args.games]
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        choices=[]
        for profile in ('assets','shared'):
            out=Path(tmp)/profile
            run(profile,out,args.threads,*args.games)
            choices.append((out.stat().st_size,out))
        size, archive=min(choices,key=lambda item:item[0])
        for i,expected in enumerate(reference):
            decoded=Path(tmp)/'restored'
            run('extract',archive,decoded,i,args.threads)
            if digest(decoded)!=expected or digest(args.games[i])!=expected:
                raise RuntimeError(f"source changed or failed verification at index {i}")
            decoded.unlink()
        # Atomic publication without replacing a concurrent writer.
        if os.name=='nt':
            archive.rename(args.output)
        else:
            os.link(archive,args.output)
        print(f"Verified {len(reference)} images, {archive.name} selected, {size} bytes")


if __name__=="__main__":
    main()
