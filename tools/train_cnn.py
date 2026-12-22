"""Train the causal delta predictor and freeze the inverse ranking used by codec 11.
Run from the repo root, with local training images as positional arguments.
"""
import numpy as np
from pathlib import Path
import argparse, hashlib
p=argparse.ArgumentParser()
p.add_argument('images',nargs='+',type=Path)
p.add_argument('--cpu',action='store_true')
p.add_argument('--steps',type=int,default=380)
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
if args.cpu:
    xp=np
else:
    import cupy as xp
    print(xp.cuda.runtime.getDeviceProperties(0)['name'],flush=True)
rng=np.random.default_rng(2027)
# Signed, circular differences. Bins reserve precise categories near zero.
cuts=np.array([-80,-40,-20,-10,-5,-2,-1,0,1,2,3,6,11,21,41])
bins=np.searchsorted(cuts,np.arange(256,dtype=np.uint8).view('i1'),side='right').astype('i4')
counts=np.zeros(4096*256,dtype='i8')
for f in args.images:
    before=counts.sum()
    with f.open('rb') as src:
        for i in range(256):
            src.seek(max(0,f.stat().st_size-32768)*i//256)
            x=np.frombuffer(src.read(32768),np.uint8)
            if len(x)<1024 or x.min()==x.max():continue
            stride=[1,1,2,4,8,16][i%6]
            a,b,c,y=x[2*stride:-stride],x[stride:-2*stride],x[:-3*stride],x[3*stride:]
            ctx=(a.astype('i4')>>4)*256+16*bins[a-b]+bins[b-c]
            np.add.at(counts,ctx*256+(y-a),1)
    print(f.name,int(counts.sum()-before),flush=True)
if not counts.sum():raise ValueError('No nonuniform training bytes')
# A convolution over three categorical taps with 64 output channels,
# a second pointwise ReLU layer and a 256-way next-difference head.
ids=np.arange(4096)
inp=np.concatenate([np.eye(16)[ids//j%16] for j in (256,16,1)],axis=1)
x=xp.asarray(inp,dtype='f')
def rand(a,b):return xp.asarray(rng.normal(0,(2/a)**.5,(a,b)),dtype='f')
w=[rand(48,64),rand(64,64),rand(64,256)]
m=[xp.zeros_like(v) for v in w];v=[j.copy() for j in m]
y=xp.asarray(counts.reshape(4096,256),dtype='f')
weights=y.sum(1,keepdims=True)
y=(y+.01)/(weights+2.56)
weight=xp.sqrt(weights);weight/=weight.sum()
for step in range(1,args.steps+2):
    a=xp.maximum(0,x@w[0]);b=xp.maximum(0,a@w[1])
    z=b@w[2];probs=xp.exp(z-z.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
    if step==1 or step>args.steps:
        loss=float(-(xp.log2(probs+1e-35)*y*weight).sum())
        print('weighted training bits',step,loss,flush=True)
    if step>args.steps:break
    e=(probs-y)*weight
    g=(e@w[2].T)*(b>0)
    h=(g@w[1].T)*(a>0)
    for i,grad in enumerate([x.T@h,a.T@g,b.T@e]):
        m[i]=.9*m[i]+.1*grad;v[i]=.999*v[i]+.001*grad**2
        w[i]-=(.004 if step<300 else .001)*m[i]/(xp.sqrt(v[i])+1e-8)
host=lambda a: a if xp is np else xp.asnumpy(a)
logits=host(z)
ranks=np.argsort(-logits,axis=1,kind='stable').astype('u1')
assert (np.sort(ranks,axis=1)==np.arange(256)).all()
args.output.mkdir(exist_ok=True,parents=True)
(args.output/'rank1.bin').write_bytes(ranks.tobytes())
(args.output/'bins1.bin').write_bytes(bins.astype('u1').tobytes())
np.savez(args.output/'cnn1.npz',*[host(t) for t in w])
print('samples',int(counts.sum()),'model',hashlib.sha256(ranks.tobytes()).hexdigest())
