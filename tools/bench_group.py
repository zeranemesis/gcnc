"""Measure a Motion collection and verify every extracted member."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('exe', type=Path)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    def run(*params):
        start = time.perf_counter()
        subprocess.run([str(args.exe.resolve()), *map(str, params)],
                       check=True, stdout=subprocess.DEVNULL)
        return time.perf_counter() - start

    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        a = Path(tmp) / 'collection.gcnc'
        elapsed = run('motion', a, args.threads, *args.inputs)
        result = dict(raw=sum(p.stat().st_size for p in args.inputs),
                      size=a.stat().st_size, seconds=elapsed, sha=digest(a))
        print(result, flush=True)
        result['members'] = []
        for i, p in enumerate(args.inputs):
            out = Path(tmp) / 'restored'
            duration = run('extract', a, out, i, args.threads)
            if digest(out) != digest(p):
                raise ValueError(f'File mismatch at index {i}')
            row = dict(index=i, raw=p.stat().st_size, seconds=duration, verified=True)
            print(row, flush=True)
            result['members'].append(row)
            out.unlink()
        with args.out.open('x', encoding='utf8') as f:
            json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
