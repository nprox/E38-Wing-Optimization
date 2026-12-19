r"""Model: GPT 6.2 Astra Extra High

Prompt
Extract only fluid_mesh from general/wingtd3/geometry.py in the supplied archive. Keep block grading, patches and tip treatment. Import its numeric and OpenFOAM-writing dependencies. Input rings are already decoded.

\begin{response}
"""
import math
from collections import defaultdict
import numpy as np
from .foam_dicts import foam_file,vector

def fluid_mesh(case,rings,mode,chord,span,depth,radial_cells=24):
    if mode=='2d':
        sec=rings
        rings=np.stack([np.column_stack((sec,np.full(len(sec),z))) for z in (0.,depth)])
    m=rings.shape[1];a=np.arange(m)*2*np.pi/m
    circular=np.column_stack((np.cos(a),np.sin(a)))
    outer=12*chord*circular/np.abs(circular).max(axis=1)[:,None]
    verts=[];blocks=[];patches=defaultdict(list)
    planes=list(rings)
    if mode=='3d':
        beyond=span/2+8*chord
        planes.append(np.column_stack((chord*circular*np.array([.5,.35]),np.full(m,beyond))))
    for i,ring in enumerate(planes):
        z=float(ring[:,2].mean())
        verts.extend(ring);verts.extend(np.column_stack((outer,np.full(m,z))))
    def block(bottom,top,cells,grading,low,high,sides):
        blocks.append(f'hex {vector(bottom+top)} {vector(cells)} simpleGrading {vector(grading)}')
        faces=[bottom[::-1],top]+[[bottom[k],bottom[(k+1)%4],top[(k+1)%4],top[k]] for k in range(4)]
        for patch,f in zip((low,high,*sides),faces):
            if patch and len(set(f))>=3:patches[patch].append(vector(f))
    for i in range(len(planes)-1):
        beyond=mode=='3d' and i==len(planes)-2
        off=2*m*i
        low='emptySides' if mode=='2d' else ('root' if i==0 else None)
        high='emptySides' if mode=='2d' else ('outerSpan' if beyond else None)
        nz=1 if mode=='2d' else (8 if beyond else max(1,math.ceil(8/(len(rings)-1))))
        for j in range(m):
            k=(j+1)%m;mid=2*math.pi*(j+.5)/m;c,s=math.cos(mid),math.sin(mid)
            patch=('right' if c>0 else 'left') if abs(c)>abs(s) else ('top' if s>0 else 'bottom')
            b=[off+j,off+m+j,off+m+k,off+k]
            block(b,[v+2*m for v in b],(radial_cells,1,nz),(1800 if mode=="3d" else 180,1,1.5 if beyond else 1),low,high,
                  (None,patch,None,None if beyond else 'wing'))
        if beyond:
            for j in range(m//2):
                k=j+1;b=[off+j,off+k,off+(-k)%m,off+(-j)%m]
                block(b,[v+2*m for v in b],(1,2,nz),(1,1,1.5),'wing','outerSpan',(None,)*4)
    seq=lambda a:'(\n'+'\n'.join(a)+'\n);\n'
    types={'wing':'wall','emptySides':'empty','root':'symmetryPlane','outerSpan':'symmetryPlane'}
    boundary=[name+' { type '+types.get(name,'patch')+'; faces '+seq(faces)+'}' for name,faces in patches.items()]
    foam_file(case,'system/blockMeshDict','scale 1;\nvertices '+seq(map(vector,verts))+'blocks '+seq(blocks)+
              'edges ();\nboundary '+seq(boundary)+'mergePatchPairs ();')
# \end{response}
