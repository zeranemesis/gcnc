import numpy as np
from pathlib import Path
def train(x,y,n,steps):
 x=np.c_[x/256,np.ones(len(x))]
 r=np.random.default_rng(42)
 a=r.normal(0,.35,(x.shape[1],12));b=r.normal(0,.3,(12,n))
 a[-1]=.5
 m=np.zeros(a.size+b.size);v=m.copy()
 for i in range(steps):
  h=np.maximum(x@a,0)
  z=h@b
  p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
  e=(p-y)/len(x)
  if n==3:e*=np.where(y[:,0:1]==1,1,18)
  g=np.r_[(x.T@((e@b.T)*(h>0))).ravel(),(h.T@e).ravel()]
  m=.9*m+.1*g;v=.999*v+.001*g*g
  d=.01*m/(np.sqrt(v)+1e-8)
  a-=d[:a.size].reshape(a.shape);b-=d[a.size:].reshape(b.shape)
 a=np.rint(a*256).astype(int);b=np.rint(b*256).astype(int)
 pred=(np.maximum(x@a,0)@b).argmax(1)
 print('counts',np.bincount(y.argmax(1)),np.bincount(pred),'training accuracy',np.mean(pred==y.argmax(1)))
 return a,b
def emit(name,a,b):
 return f'pub const {name}_A:[[i32;{len(a)}];12]={a.T.tolist()};\npub const {name}_B:[[i32;12];{b.shape[1]}]={b.T.tolist()};\n'
d=np.loadtxt('training/delta.txt')
cost=d[:,8:].copy();cost[:,1:]+=64
a,b=train(d[:,:8],np.eye(3)[cost.argmin(1)],3,550)
s=emit('DELTA',a,b)
d=np.loadtxt('training/layout.txt')
a,b=train(d[:,:-1],np.eye(2)[d[:,-1].astype(int)],2,1000)
Path('src/weights.rs').write_text(s+emit('LAYOUT',a,b))
