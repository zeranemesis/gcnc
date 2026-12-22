"""Fit a causal JPEG symbol classifier. Export integer CDF frequencies only."""
import numpy as np
from pathlib import Path
import sys,hashlib
xp=np
if '--gpu' in sys.argv:
 import cupy as xp
 print(xp.cuda.runtime.getDeviceProperties(0)['name'],flush=True)
rng=np.random.default_rng(411)
counts=np.fromfile(sys.argv[1],dtype='<u8').reshape(272,256)
codes=np.fromfile(sys.argv[3],dtype='u1').reshape(4,256,3)[:,:,0]
idx=np.arange(272)
tables=np.where(idx<16,idx//8,2+(idx-16)//128)
valid=codes[tables]>0
assert not counts[~valid].any() and counts.sum()>100000
X=np.column_stack([np.eye(4)[tables],np.eye(8)[np.where(idx<16,idx%8,(idx-16)//16%8)],np.eye(4)[idx//4%4],np.eye(4)[idx%4]])
x=xp.asarray(X,dtype='f')
def rand(a,b):return xp.asarray(rng.normal(0,(2/a)**.5,(a,b)),dtype='f')
w=[rand(20,64),rand(64,64),rand(64,256)]
m=[xp.zeros_like(t) for t in w];v=[j.copy() for j in m]
y=xp.asarray(counts,dtype='f')
weight=xp.sqrt(y.sum(1,keepdims=True));weight/=weight.sum()
y/=xp.maximum(1,y.sum(1,keepdims=True))
mask=xp.asarray(valid)
for step in range(501):
 a=xp.maximum(0,x@w[0]);b=xp.maximum(0,a@w[1])
 z=xp.where(mask,b@w[2],-1e6)
 pr=xp.exp(z-z.max(1,keepdims=True));pr/=pr.sum(1,keepdims=True)
 if step in [0,500]: print(step,float(-(xp.log2(pr+1e-35)*y*weight).sum()),flush=True)
 if step==500:break
 e=(pr-y)*weight;g=(e@w[2].T)*(b>0);h=(g@w[1].T)*(a>0)
 for i,grad in enumerate([x.T@h,a.T@g,b.T@e]):
  m[i]=.9*m[i]+.1*grad;v[i]=.999*v[i]+.001*grad**2
  w[i]-=(.004 if step<350 else .001)*m[i]/(xp.sqrt(v[i])+1e-8)
pred=pr if xp is np else xp.asnumpy(pr)
# Ensure all symbols remain representable. Allocate spare mass by largest remainder.
freq=np.zeros_like(counts,dtype='<u2')
for i,row in enumerate(pred):
 q=row.astype(float)
 q/=q.sum()
 target=q*(4096-valid[i].sum())
 r=np.floor(target).astype(int)+valid[i]
 order=np.argsort(-(target%1),kind='stable')
 r[order[:4096-r.sum()]]+=1
 assert r.sum()==4096 and np.array_equal(r>0,valid[i])
 freq[i]=r
print(int(counts.sum()),hashlib.sha256(freq.tobytes()).hexdigest())
Path(sys.argv[2]).write_bytes(freq.tobytes())
