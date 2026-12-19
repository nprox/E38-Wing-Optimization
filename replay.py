from pathlib import Path
import json
import numpy as np
import torch
from TD3 import inputs,LIFT,DRAG,SCORE
from environment import D,width,designs,loads,high,low,project,validate,MIN_LIFT

def noise(n):
    return torch.cat([torch.randn(n,w)*(.12/w) for w in width],1).clamp(-.22,.22)

def result_file(folder,i):
    return folder/'trials'/f'{i:06d}.json'

class replay:
    def __init__(self,folder,state):
        self.obs={}
        self.edges=[]
        self.elite=[]
        self.moved=[]
        for k,s in state['seeds'].items():
            self.obs[k]=np.asarray(s,dtype='f')
        if state.get('recent'):
            with np.load(folder/'recent.npz') as archive:
                for i,g,force in zip(archive['index'],archive['g'],archive['loads'],strict=True):
                    validate(g)
                    self.obs[f'archive_{i}']=inputs(g,*force)
        for i in range(1,state['count']+1):
            record=json.loads(result_file(folder,i).read_text())
            if record['id']!=i:raise ValueError(f'Bad trial {i}')
            self.add(record)

    def add(self,r):
        if r['status']!='done':return
        s=self.obs[r['parent']]
        a=np.asarray(r['a'],dtype='f')
        t=inputs(r['g'],r['lift_n'],r['drag_n'])
        j=len(self.edges)
        if s[LIFT]>=37:self.elite.append(j)
        if abs(a[-1])>1e-5:self.moved.append(j)
        self.edges.append((s,a,t))
        self.obs[str(r['id'])]=t

    def batch(self,rng):
        moved=min(12,len(self.moved))
        elite=16 if self.elite else 0
        ix=rng.integers(len(self.edges),size=96-elite-moved).tolist()
        if elite:ix+=rng.choice(self.elite,elite).tolist()
        if moved:ix+=rng.choice(self.moved,moved).tolist()
        return tuple(torch.from_numpy(np.stack(v)) for v in zip(*(self.edges[i] for i in ix)))

    def choose(self,rng):
        ids=list(self.obs)
        top=lambda pool:sorted(pool,key=lambda k:-self.obs[k][SCORE])[:24]
        good=top(ids)
        passed=sorted([k for k in ids if self.obs[k][LIFT]>=MIN_LIFT],key=lambda k:self.obs[k][DRAG])[:24]
        short=[k for k in ids if self.obs[k][D-1]<high-1e-5]
        pools=[good,passed or good,ids,top(short) or good,short or ids]
        pool=pools[rng.choice(5,p=[.28,.23,.09,.25,.15])]
        return str(rng.choice(pool))

    @torch.no_grad()
    def propose(self,actor,rng,i):
        parent=self.choose(rng)
        s=self.obs[parent]
        x=torch.from_numpy(s)[None]
        size=float(rng.choice([.12,.25,.45,.75],p=[.25,.35,.25,.15]))
        amp=float(rng.choice([0.,.05,.15,.30],p=[.35,.25,.25,.15]))
        eps=np.hstack([rng.normal(size=w)*amp*size/w for w in width]).astype('f')
        if rng.random()<.65:
            z=rng.uniform(-1.,1.)
            if s[D-1]>=high-.005:z=-abs(z)
            if s[D-1]<=low+.005:z=abs(z)
            eps[-1]=z
        raw=actor(x)*size+torch.from_numpy(eps)
        g,a=project(x[:,:D],raw)
        g,a=g[0].numpy(),a[0].numpy()
        validate(g)
        return dict(id=i,parent=parent,parent_J=float(s[SCORE]),g=g.tolist(),a=a.tolist(),
                    audit=bool(rng.random()<.10),scale=size,amplitude=amp)
