"""Windows, Python 3.11+. From repository root run python tools/measure.py game.iso game.3ds.
Uses temporary outputs. Reported MiB are approximate peak working sets sampled via Windows.
"""
import subprocess as sp, pathlib as pl, hashlib, time, ctypes as ct, statistics, tempfile, sys

def run(*a):
    p = sp.Popen([str(exe), *map(str, a)], stdout=sp.PIPE)
    mem = (ct.c_size_t * 10)()
    peak = 0
    while p.poll() is None:
        if ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(int(p._handle)), ct.byref(mem), ct.sizeof(mem)):
            peak = max(peak, mem[1])
        time.sleep(0.015)
    out = p.stdout.read().decode().strip()
    if p.returncode:
        raise RuntimeError(out)
    return (out, round(peak / 2 ** 20, 1))
exe = pl.Path('target/release/native-neuro.exe')

def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
for g in sys.argv[1:]:
    print(pl.Path(g).name, flush=True)
    with tempfile.TemporaryDirectory(dir='target') as d:
        root = pl.Path(d)
        for mode in ('play', 'compress'):
            packed = root / mode
            raw = root / (mode + '.restored')
            print(run(mode, g, packed, 32 if mode == 'play' else 256, 14), flush=True)
            print(run('decompress', packed, raw, 14), flush=True)
            if sha(g) != sha(raw):
                raise ValueError('restored image differs')
            print('SHA256 OK', flush=True)
            if mode == 'play':
                size = min(65536, pl.Path(g).stat().st_size)
                times = []
                with open(g, 'rb') as orig:
                    for j in range(15):
                        offset = (pl.Path(g).stat().st_size - size) * (2 * j + 1) // 30
                        tmp = root / str(j)
                        out, _ = run('read', packed, tmp, offset, size, 14)
                        orig.seek(offset)
                        if tmp.read_bytes() != orig.read(size):
                            raise ValueError('range differs')
                        times.append(float(out.split()[-1][:-1]) * 1000)
                print(size, 'bytes median/max ms', statistics.median(times), max(times), flush=True)
