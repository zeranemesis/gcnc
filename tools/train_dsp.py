"""Train the causal packet predictor and freeze the rankings and distributions for codec 13.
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
counts=np.zeros(4096*16,dtype='i8')
for f in args.images:
    before=counts.sum()
    with f.open('rb') as src:
        for i in range(512):
            src.seek(max(0,f.stat().st_size-65536)*i//512)
            x=np.frombuffer(src.read(65536),np.uint8)
            if len(x)!=65536:continue
            u=x[:2048].reshape(-1,8)
            if (u>=128).sum()<=500 or ((u==0)|(u==255)).sum()>=120:continue
            bad=((u>=128)|((u&15)>12)).sum(0)
            phase=bad.argmin()
            if bad[phase]>=15:continue
            rows=x[phase:phase+65528].reshape(-1,8)
            y=np.stack([rows[:,1:]>>4,rows[:,1:]&15],2).reshape(-1,14).astype('i4')
            prev=np.pad(y[:,:-1],((0,0),(1,0)))
            peak=np.minimum(7,np.maximum.accumulate(np.minimum(prev,16-prev),axis=1))
            ctx=((rows[:,0:1].astype('i4')&15)==0)*2048+peak*256+np.arange(14)*16+prev
            counts+=np.bincount((ctx*16+y).ravel(),minlength=65536)
    print(f.name,int(counts.sum()-before),flush=True)
if not counts.sum():raise ValueError('No valid packets')
args.output.mkdir(exist_ok=True,parents=True)
for width in (32,96):
    rng=np.random.default_rng(2027)
    ids=np.arange(4096)
    inp=np.concatenate([np.eye(16)[ids//j%16] for j in (256,16,1)],axis=1)
    x=xp.asarray(inp,dtype='f')
    def rand(a,b):return xp.asarray(rng.normal(0,(2/a)**.5,(a,b)),dtype='f')
    w=[rand(48,width),rand(width,width),rand(width,16)]
    m=[xp.zeros_like(v) for v in w];v=[j.copy() for j in m]
    y=xp.asarray(counts.reshape(4096,16),dtype='f')
    weights=y.sum(1,keepdims=True)
    y=(y+.01)/(weights+.16)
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
    assert (np.sort(ranks,axis=1)==np.arange(16)).all()
    
    prob=host(probs)
    entropy=-(prob*np.log2(prob+1e-35)).sum(1)
    groups=np.searchsorted([2.5,2.95,3.2,3.4,3.55,3.7,3.85],entropy)
    by_rank=np.take_along_axis(counts.reshape(-1,16),ranks,axis=1)
    hist=np.stack([by_rank[groups==i].sum(0)+1 for i in range(8)])
    cdf=np.cumsum(hist,1)*1008//hist.sum(1,keepdims=True)+np.arange(1,17)
    table=np.column_stack([groups,ranks]).astype('u1').tobytes()+cdf[:,:15].astype('<u2').tobytes()
    (args.output/f'dsp{width}.bin').write_bytes(table)
    print(width,counts.sum(),hashlib.sha256(table).hexdigest(),flush=True)
