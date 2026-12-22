"""Run from repository root with Python 3.11+. Pass executable, mode, then images."""
import hashlib
import pathlib
import statistics
import subprocess
import sys
import tempfile
import re

exe, mode, *games = sys.argv[1:]


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').digest()


def run(*args):
    log = subprocess.check_output([exe, *map(str,args)]).decode()
    if args[0] in ('hybrid','library'):
        print(log.strip())
    return float(re.search(r'in ([\d.]+)s', log)[1])


with tempfile.TemporaryDirectory(dir='target') as folder:
    root = pathlib.Path(folder)
    packed = root / 'archive'
    if mode == 'library':
        elapsed = run('library',packed,14,*games)
        print('collection', packed.stat().st_size, elapsed, flush=True)
    for i, game in enumerate(map(pathlib.Path,games)):
        raw = root / 'restored'
        if mode != 'library':
            elapsed = run(mode,game,packed,*([14] if mode in ('auto','compact','hybrid') else [32,14]))
            decode = run('decompress',packed,raw,14)
        else:
            decode = run('extract',packed,raw,i,14)
        if sha(raw)!=sha(game):
            raise ValueError('SHA-256 mismatch')
        raw.unlink()
        times=[]
        with game.open('rb') as f:
            for j in range(15):
                offset=(game.stat().st_size-65536)*(2*j+1)//30
                t=run('read',packed,raw,offset,65536,14,*([i] if mode=='library' else []))
                f.seek(offset)
                if f.read(65536)!=raw.read_bytes():
                    raise ValueError('bad range')
                raw.unlink()
                times.append(round(t*1000))
        print(game.name,game.stat().st_size,packed.stat().st_size,elapsed,decode,statistics.median(times),max(times),'OK',flush=True)
        if mode!='library':
            packed.unlink()
