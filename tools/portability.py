from pathlib import Path
import tempfile,hashlib,subprocess,sys,ctypes as ct,random
exe=Path(sys.argv[1]).resolve()
x86=Path(sys.argv[2]).resolve()
def run(cmd,ok=True):
 p=subprocess.run(cmd,capture_output=True)
 if (p.returncode==0)!=ok:raise RuntimeError((cmd,p.stdout,p.stderr))
 return p.stdout.decode()
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
lib=ct.CDLL(str(exe.with_name('gcnc_core.dll')))
lib.gcnc_open.argtypes=[ct.c_char_p,ct.c_uint32]
lib.gcnc_open.restype=ct.c_void_p
lib.gcnc_read.argtypes=[ct.c_void_p,ct.c_uint64,ct.c_void_p,ct.c_uint32]
lib.gcnc_read.restype=ct.c_int64
lib.gcnc_size.argtypes=[ct.c_void_p]
lib.gcnc_size.restype=ct.c_uint64
lib.gcnc_close.argtypes=[ct.c_void_p]
lib.gcnc_close.restype=None
for i in [2,0]:
 a=Path('target/pc-%d.gcnc'%i)
 src=Path(sys.argv[3 if i==2 else 4])
 expected=sha(src)
 assert expected in run([x86,'verify',a,sha(a)])
 h=lib.gcnc_open(str(a).encode(),0)
 assert h and lib.gcnc_size(h)==src.stat().st_size
 try:
  r=random.Random(67)
  size=src.stat().st_size
  with src.open('rb') as f:
   for j in range(160):
    offset=j*32768 if j<96 else r.randrange(size)
    if j==159:offset=size-2
    n=r.choice([8192,32768,65536,131072])
    dst=ct.create_string_buffer(n)
    num=lib.gcnc_read(h,offset,dst,n)
    f.seek(offset)
    assert num==min(n,size-offset) and dst.raw[:num]==f.read(n)
 finally:lib.gcnc_close(h)
 print('Reader OK',i,expected)
 if i==2:
  with tempfile.TemporaryDirectory(dir='target') as d:
   root=Path(d);b=root/'copy.gcnc';output=root/'output'
   import shutil
   sample=root/'image';shutil.copyfile(src,sample)
   run([x86,'compact',sample,b,'1']);run([exe,'compact',sample,root/'x64','8'])
   assert sha(root/'x64')==sha(b)==sha('target/mobile-2.gcnc')
   run([exe,'verify',a,'0'*64],False)
   x=a.read_bytes()
   for loc in [0,4,len(x)//2,len(x)-41,-1,None]:
    y=bytearray(x)
    if loc is None:y=y[:-200]
    else:y[loc]^=1
    b.write_bytes(y)
    run([exe,'verify',b],False);run([exe,'decompress',b,output],False)
    assert not output.exists()
   print('compact x86 serial == x64 parallel == Android, 6 corruptions rejected, no bad output')

