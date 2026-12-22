"""Sample 64 KiB reads via the shipped DLL, checking every byte against the game."""
import ctypes as c
from pathlib import Path
import statistics
import sys
import time

dll, archive, image = sys.argv[1:]
api = c.CDLL(str(Path(dll).resolve()))
api.gcnc_open.argtypes = [c.c_char_p, c.c_uint32]
api.gcnc_open.restype = c.c_void_p
api.gcnc_read.argtypes = [c.c_void_p, c.c_uint64, c.c_void_p, c.c_uint32]
api.gcnc_read.restype = c.c_int64
api.gcnc_close.argtypes = [c.c_void_p]
api.gcnc_close.restype = None
buf = c.create_string_buffer(65536)
samples = [[], []]
for run in range(3):
    client = api.gcnc_open(archive.encode(),0)
    assert client
    try:
        with open(image,'rb') as f:
            for j in range(31):
                offset = ((Path(image).stat().st_size-65536)//62)*(2*j+1)
                f.seek(offset)
                expected = f.read(65536)
                for times in samples:
                    start = time.perf_counter_ns()
                    n = api.gcnc_read(client,offset,buf,65536)
                    times.append((time.perf_counter_ns()-start)/1000)
                    assert n==65536 and buf.raw==expected
    finally:
        api.gcnc_close(client)
print(Path(image).name,'first and immediate repeat, median / p95 in us',
      [(round(statistics.median(t),1),round(sorted(t)[88],1)) for t in samples])
