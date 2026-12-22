"""Build the canonical scan codebook from one complete THP DHT payload."""
from pathlib import Path
import sys
data=Path(sys.argv[1]).read_bytes()
out=bytearray(4*256*3)
while data:
    kind=data[0]
    assert kind in [0,1,16,17]
    base=(kind//16*2+kind%16)*256
    code=0
    at=17
    for length,n in enumerate(data[1:17],1):
        for sym in data[at:at+n]:
            j=3*(base+sym)
            assert code<2**length and not out[j] and (sym&15)<=11
            out[j:j+3]=bytes([length])+code.to_bytes(2,'little')
            code+=1
        at+=n
        code*=2
    data=data[at:]
assert sum(v>0 for v in out[::3])>=200
Path(sys.argv[2]).write_bytes(out)
