r"""Model: GPT 6.2 Astra Extra High

Prompt
Connect the six-head TD3 project's 151-value physical wing state to the user's
existing PyTorch mesher and the OpenFOAM backend. Read 50 descending angular
Lobatto radius controls, close the seam and use barycentric interpolation at
75 uniform ascending angles. Decode the 25 chord, thickness and local incidence
profiles and the 24 panel directions plus independent tip tilt onto 50 stations.
Preserve batch, dtype, device and gradients up to the CFD boundary. Return mesh,
half-wing reference area and global inflow angle. Accept the user's mesher as a
callable. Keep policy, state advance, reset, reward and training with the author.

\begin{response}
"""
import math
import torch
from wing_backend import evaluate

def _interpolate(nodes,x,values):
    """Shared 1D Lobatto nodes and queries; values carry any leading batch axes."""
    w=torch.ones_like(nodes)
    w[1::2]*=-1
    w[[0,-1]]*=.5
    d=x[:,None]-nodes
    pivot=d.abs().argmin(-1,keepdim=True)
    nearest=d.gather(1,pivot)
    # Scale each barycentric row by its nearest distance, including exact hits.
    safe=d.scatter(1,pivot,1.)
    terms=w*(nearest/safe).scatter(1,pivot,1.)
    return values@(terms/terms.sum(-1,keepdim=True)).T

def decode_state(geometry,mesher,*,stations=50,perimeter=75,chord=.22,span=1.9,y=1/9):
    """Return (B,L*R,3) vertices, shared faces, (B,) half-areas and (B,) inflow angles."""
    g=torch.as_tensor(geometry)
    if g.ndim==1:g=g[None,:]
    if g.ndim!=2 or g.shape[-1]!=151 or not g.shape[0]:
        raise ValueError('Expected one 151-value geometry or a batch (B,151)')
    if g.dtype not in (torch.float32,torch.float64):
        raise ValueError('Use float32 or float64 physical controls')
    if type(stations) is not int or stations<2 or type(perimeter) is not int or perimeter<3:
        raise ValueError('Expected at least two stations and three perimeter nodes')
    if not all(math.isfinite(k) and k>0 for k in (chord,span)):
        raise ValueError('Chord and span must be positive finite lengths')
    def grid(a,b,n):
        return torch.linspace(a,b,n,device=g.device,dtype=g.dtype)
    radius,length,phi,thickness,incidence,alpha=g.split((50,25,25,25,25,1),dim=-1)
    angle_nodes=torch.pi*(1+grid(0,torch.pi,51).cos())
    theta=2*torch.pi*torch.arange(perimeter,device=g.device,dtype=g.dtype)/perimeter
    radial=_interpolate(angle_nodes,theta,torch.cat((radius,radius[:,:1]),dim=-1))

    eta=grid(0,1,stations)
    nodes=(1-grid(0,torch.pi,25).cos())/2
    length,thickness,incidence=_interpolate(nodes,eta,torch.stack((length,thickness,incidence))).unbind(0)
    panel_nodes=(1-grid(0,torch.pi,24).cos())/2
    bends=_interpolate(panel_nodes,grid(0,1,stations-1),phi[:,:-1].cumsum(-1))
    tilt=torch.cat((bends,phi[:,-1:]),dim=-1)
    vertices,faces=mesher(radial,length,tilt,thickness,-incidence,a_2=span/2,y=y,chord_length=chord)
    area=chord*(span/2)*torch.trapezoid(length,eta,dim=-1)
    return vertices,faces,area,alpha[:,0]

def evaluate_state(root,geometry,mesher,*,stations=50,perimeter=75,chord=.22,span=1.9,y=1/9,**flow):
    """Evaluate one physical state with steady3d; pass speed, ranks or timeout in flow."""
    with torch.no_grad():
        vertices,faces,area,alpha=decode_state(geometry,mesher,stations=stations,perimeter=perimeter,
                                               chord=chord,span=span,y=y)
    if len(vertices)!=1:
        raise ValueError('evaluate_state accepts one wing per CFD case')
    return evaluate(root,vertices[0],faces,engine='steady3d',stations=stations,alpha=alpha.item(),
                    area=area.item(),chord=chord,span=span,**flow)
# \end{response}


# The final policy uses a 25 x 56 surface and a separate half-span entry.
from pathlib import Path
import json
import numpy as np
from wing_backend import parameters as prm
from wing_mesher import mesher
from wing_score import objective,MIN_LIFT

data=Path(__file__).resolve().parent/'data'
width=(50,25,25,25,25,1,1)
D=sum(width)
low,high,step=.20,.95,.075
limits=prm.Limits()
base,present,_=prm.initial()
active=present.copy()
active[[0,25,50,75,125]]=0
active[151:]=0
mask=torch.tensor(np.r_[active[:151],1],dtype=torch.bool)
budget=torch.repeat_interleave(torch.tensor([*limits.budgets[:6],step]),torch.tensor(width))

# Saved section coordinates are nonuniform along the chord.
profile=np.array(json.loads((data/'profile.json').read_text()))
theta=np.arccos(np.clip(2*profile-1,-1,1))
theta[len(theta)//2+1:]=2*np.pi-theta[len(theta)//2+1:]
basis=np.stack([np.interp(theta,np.arange(50)*2*np.pi/50,v,period=2*np.pi) for v in np.eye(50)],axis=1)

def project(g,a):
    if g.ndim!=2 or g.shape!=a.shape or g.shape[1]!=D:
        raise ValueError('Expected geometry and action of shape (B,152)')
    full=torch.cat((g[:,:151],g.new_tensor(base[151:]).expand(len(g),-1)),dim=-1)
    obs=dict(geometry=full,present=g.new_tensor(present).expand_as(full),
             active=g.new_tensor(active).expand_as(full))
    nxt,applied=prm.feasible(obs,torch.nn.functional.pad(a[:,:151],(0,25)),limits)
    span=g[:,-1:]
    new=(span+step*a[:,-1:].clamp(-1,1)).clamp(low,high)
    return torch.cat((nxt[:,:151],new),-1),torch.cat((applied[:,:151],(new-span)/step),-1)

def validate(g):
    if g.shape!=(D,) or not low-1e-7<=g[-1]<=high+1e-7:
        raise ValueError('Invalid geometry or projected half-span')
    x=base.copy()
    x[:151]=g[:151]
    prm.validate(x,present,limits)
    if abs(g[125])>1e-6 or np.abs(np.diff(g[100:125])).max()>.120001:
        raise ValueError('Invalid root incidence or local thickness change')

def vertices(g):
    r,l,phi,z,twist,alpha,span=g.reshape(-1,D).split(width,dim=-1)
    r=r@r.new_tensor(basis).T
    phi=torch.cat((phi[:,:1],phi[:,1:-1].cumsum(1),phi[:,-1:]),1)
    v,_=mesher(r,l,phi,z,-twist,a_2=span,theta=r.new_tensor(theta))
    return v[:,:,[1,2,0]]

def area(g):
    l=g[50:75]
    return float(.22*float(g[-1])*((l[:-1]+l[1:])*.5).mean())

with np.load(data/'designs.npz') as archive:
    names=archive['names'].tolist()
    designs={k:archive[k] for k in names}
    loads={k:archive[k+'_loads'] for k in names}
    saved={k:archive[k+'_vertices'] for k in names}
    tri=archive['tri']

# Close the root for validation. Gmsh replaces it with the symmetry plane.
root=(tri[-54:]-24*56)[:,::-1]
faces=np.vstack((tri,root))

def evaluate_design(folder,g,*,speed=10.,ranks=4,training=False,audit=False,v=None):
    g=np.asarray(g,dtype=float)
    if v is None:
        validate(g)
        v=vertices(torch.as_tensor(g))[0].detach().numpy()
    if not np.isfinite(v).all() or abs(v[:,2].max()-g[-1])>1e-6:
        raise ValueError('Invalid wing surface')
    result=evaluate(folder,v[:,[2,0,1]],faces,engine='steady3d',stations=25,alpha=float(g[150]),
                    area=area(g),span=2*float(g[-1]),speed=speed,ranks=ranks,
                    timeout=1200.,training=training,audit=audit)
    if not result.get('screened') and speed==10:
        result['J']=objective(result['lift_n'],result['drag_n'])
        result['qualified']=result['lift_n']>=MIN_LIFT
    return result
