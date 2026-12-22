import sys,struct,subprocess
from pathlib import Path
dht=Path(sys.argv[3]).read_bytes()
p=subprocess.Popen([sys.argv[1],sys.argv[4]],stdin=subprocess.PIPE,stdout=open(sys.argv[2],"wb"))
for fn in sys.argv[5:]:
 n=0
 with open(fn,'rb') as f:
  f.seek(0x424);off,size=struct.unpack('>II',f.read(8))
  assert size<=10_000_000
  f.seek(off);buf=f.read(size)
  num=struct.unpack_from('>I',buf,8)[0]
  for i in range(num):
   ptr,pos,sz=struct.unpack_from('>III',buf,i*12)
   if ptr>>24 or sz<64:continue
   j=12*num+ptr
   if not buf[j:buf.find(b'\0',j)].lower().endswith(b'.thp'):continue
   f.seek(pos);b=f.read(64)
   if b[:4]!=b'THP\0':continue
   count,length=struct.unpack_from('>II',b,20)
   at=struct.unpack_from('>I',b,40)[0]
   f.seek(pos+at)
   for ii in range(min(count,3000)):
    if length<12 or length>4<<20 or at+length>sz:break
    b=f.read(length)
    nxt,_,v=struct.unpack_from('>III',b)
    j=next((k for k in (16,12,20) if b[k:k+2]==b'\xff\xd8'),None)
    if j and dht in b[:1024] and v+j<=length and 1024<=v<=1048576 :
     k=b.find(b'\xff\xda',j,j+v)
     if k>=0:
      scan=b[k+2+int.from_bytes(b[k+2:k+4],'big'):j+v]
      p.stdin.write(struct.pack('<I',len(scan))+scan)
      n+=len(scan)
    at+=length;length=nxt
 print(Path(fn).name,n,flush=True)
p.stdin.close()
assert p.wait()==0

