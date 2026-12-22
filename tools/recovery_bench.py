"""Run with Python 3.11+ and old, new, cross-arch executables followed by image paths."""
from pathlib import Path
import tempfile, hashlib, subprocess, statistics, sys, time

old, new, other, *games = sys.argv[1:]

def run(exe, *args, fail=False):
    t = time.perf_counter()
    r = subprocess.run([exe, *map(str,args)], capture_output=True)
    elapsed = time.perf_counter() - t
    assert (r.returncode != 0) == fail, (args, r.stderr)
    return elapsed

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').digest()

def flip(path, *positions):
    with path.open('r+b') as f:
        for i in positions:
            f.seek(i)
            x = f.read(1)[0]
            f.seek(i)
            f.write(bytes([x^255]))

for game in map(Path,games):
    with tempfile.TemporaryDirectory(dir='target') as d:
        a, raw, side, fixed = [Path(d)/x for x in ('a','raw','side','fixed')]
        original = sha(game)
        references = {}
        sizes = {}
        results = {old:[],new:[]}
        for pair in [(old,new),(new,old),(old,new)]:
            for exe in pair:
                c = run(exe,'auto',game,a,14)
                r = run(exe,'decompress',a,raw,14)
                assert sha(raw)==original
                raw.unlink()
                digest = sha(a)
                if exe not in references:
                    references[exe] = digest
                    sizes[exe] = a.stat().st_size
                    if exe == old:
                        run(new,'verify',a,digest.hex())
                assert digest == references[exe]
                results[exe].append((c,r))
                if len(results[new])!=3:
                    a.unlink()
        reference = references[new]
        size = a.stat().st_size
        p = run(new,'protect',a,side)
        s = side.stat().st_size
        with a.open('rb') as stream:
            magic=stream.read(4)
        if magic==b'GCA3':
            run(old,'verify',a,reference.hex(),fail=True)
        else:
            run(old,'verify',a,reference.hex())
        rows = min(16,(size+1048575)//1048576)
        gap = 16384*rows
        flip(a,0,gap,2*gap)
        run(new,'repair',a,side,fixed,fail=True)
        assert not fixed.exists()
        flip(a,2*gap)
        rep = run(new,'repair',a,side,fixed)
        assert sha(fixed)==reference
        run(other,'repair',a,side,fixed,fail=True)
        assert sha(fixed)==reference
        fixed.unlink()
        flip(a,0,gap)
        with a.open('r+b') as f:
            f.truncate(size-16384)
        run(other,'repair',a,side,fixed)
        assert sha(fixed)==reference
        fixed.unlink()
        flip(side,50)
        run(other,'repair',a,side,fixed,fail=True)
        assert not fixed.exists()
        print(game.name,magic.decode(),game.stat().st_size,sizes[old],size,s, 'protect/repair',round(p,4),round(rep,4),flush=True)
        for key,v in results.items():
            print(key,[round(statistics.median(x),4) for x in zip(*v)],v,flush=True)
