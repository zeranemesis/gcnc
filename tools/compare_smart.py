"""Measure GCNC CLI builds against the same images. Python 3.11+."""
from pathlib import Path
import argparse
import hashlib
import json
import statistics
import subprocess
import tempfile
import time

def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def timed(*cmd):
    start = time.perf_counter()
    subprocess.run(list(map(str, cmd)), check=True, stdout=subprocess.DEVNULL)
    return time.perf_counter() - start

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--best', type=Path, required=True)
    parser.add_argument('--smart', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--rounds', type=int, choices=range(1,11), default=3)
    parser.add_argument('images', nargs='+', type=Path)
    args = parser.parse_args()
    games = [p.resolve(strict=True) for p in args.images]
    checks = [digest(p) for p in games]
    result = {k:dict(pack=[], extract=[]) for k in ('best','smart')}
    for r in range(args.rounds):
        order = ['best','smart'] if r%2==0 else ['smart','best']
        with tempfile.TemporaryDirectory() as work:
            for mode in order:
                exe = getattr(args, mode).resolve(strict=True)
                a = Path(work)/mode
                res = result[mode]
                res['pack'].append(timed(exe,mode,a,args.threads,*games))
                h = digest(a)
                if h != res.setdefault('sha256',h):
                    raise ValueError('Non-deterministic archive')
                res['bytes'] = a.stat().st_size
                duration = 0
                for i, original in enumerate(checks):
                    out = Path(work)/'restored'
                    duration += timed(exe,'extract',a,out,i,args.threads)
                    if digest(out) != original:
                        raise ValueError('Restored image mismatch')
                    out.unlink()
                res['extract'].append(duration)
                a.unlink()
    if [digest(p) for p in games] != checks:
        raise ValueError('Input changed')
    for item in result.values():
        for key in ('pack','extract'):
            item[key+'_median_s'] = statistics.median(item[key])
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
