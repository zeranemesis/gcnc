"""Python 3.11+. Pass the previous x64 CLI, current x64 CLI, x86 CLI and a game."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

old, native, other, game = sys.argv[1:]


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(*args, fail=False, scalar=False):
    env = os.environ.copy()
    if scalar:
        env['GCNC_SCALAR'] = '1'
    result = subprocess.run(args, capture_output=True, env=env)
    if (result.returncode != 0) != fail:
        raise RuntimeError((args, result.stderr))
    return result.stdout.decode()


with tempfile.TemporaryDirectory(dir="target") as folder:
    root = Path(folder)
    source = sha(game)
    hashes = []
    for i, (exe, threads) in enumerate([(old, 4), (native, 1), (native, 16), (other, 4)]):
        a = root / str(i)
        run(exe, 'compact', game, a, str(threads), scalar=i == 1)
        assert source in run(native, 'verify', a, sha(a))
        if i:
            hashes.append(sha(a))
    assert len(set(hashes)) == 1
    print('Compact scalar, parallel and x86 streams match', hashes[0])

    for i, exe in enumerate([old, native]):
        archive = root / ('collection' + str(i))
        run(exe, 'library', archive, '8', game, game)
        restored = root / ('game' + str(i))
        run(other, 'extract', archive, restored, '1', '4')
        assert sha(restored) == source
    print('Shared references restored across versions')

    data = (root / '2').read_bytes()
    bad = root / 'bad'
    output = root / 'output'
    for pos in [3, 4, len(data)//2, -41, -1, None]:
        damaged = bytearray(data)
        if pos is None:
            del damaged[-200:]
        else:
            damaged[pos] ^= 1
        bad.write_bytes(damaged)
        run(native, 'verify', bad, fail=True)
        run(native, 'decompress', bad, output, fail=True)
        assert not output.exists()
    print('Six corruptions rejected without publishing an output')
