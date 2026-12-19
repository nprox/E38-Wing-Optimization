"""One shared action/geometry contract for the policy, replay and solver."""
from dataclasses import dataclass
from .angle_step import apply_action
import math
import numpy as np
import torch

NAMES=('r','l','phi','z_scalar','twist','attack','pivot_y')
WIDTHS=(50,25,25,25,25,1,25)
ENDS=np.cumsum((0,*WIDTHS))
SLICES={k:slice(int(i),int(j)) for k,i,j in zip(NAMES,ENDS[:-1],ENDS[1:])}
SIZE=int(ENDS[-1])
RAD=math.pi/180

@dataclass(frozen=True)
class Limits:
    budgets:tuple=(.045,.12,8*RAD,.20,25*RAD,3*RAD,.25)
    min_pair_sum:float=.008
    min_z:float=.35
    max_z:float=1.8
    chord_slope:float=3.5
    bend_limit:float=60*RAD
    twist_gap_deg:float=5.
    def __post_init__(self):
        if not 0<self.twist_gap_deg<=20:raise ValueError("Invalid adjacent incidence limit")
        if len(self.budgets)!=len(NAMES) or not all(math.isfinite(x) and x>0 for x in self.budgets):
            raise ValueError('Supply one positive physical update budget per group')
        if not (0<self.min_pair_sum<1 and 0<self.min_z<=1<=self.max_z and self.chord_slope>=1 and 0<self.bend_limit<math.pi/2):
            raise ValueError('Invalid geometry limits')

def nodes(n):
    # Unique perimeter nodes. Their chord projections are Lobatto nodes on each skin.
    return np.arange(n)*2*np.pi/n

def reference_r(n):
    theta=nodes(n)
    x=(1+np.cos(theta))/2
    h=.6*(.2969*np.sqrt(x)-.126*x-.3516*x*x+.2843*x**3-.1036*x**4)
    amp=np.divide(h,np.abs(np.sin(theta)),out=np.zeros_like(x),where=np.abs(np.sin(theta))>1e-10)
    # Endpoint amplitudes do not move the endpoints. Values use the analytic limits.
    amp[[0,n//2]]=(0.,.6*.2969/2)
    return amp

def initial(mode='3d',radial=50,stations=25,locked=()):
    if mode not in ('2d','3d') or radial%2 or not 8<=radial<=50:raise ValueError('Invalid mode or radial resolution')
    n=1 if mode=='2d' else stations
    if mode=='3d' and not 2<=n<=25:raise ValueError('3D needs 2 to 25 stations')
    g=np.zeros(SIZE,'f');p=np.zeros_like(g)
    for name,count in zip(NAMES,(radial,n,n,n,n,1,n if mode=='3d' else 0)):p[SLICES[name]][:count]=1
    g[:radial]=reference_r(radial)
    g[SLICES['l']][:n]=1-.45*np.linspace(0,1,n)
    g[SLICES['z_scalar']][:n]=1
    active=np.zeros_like(p); active[SLICES['phi']]=p[SLICES['phi']]
    if mode=='3d':
        for k in ('l','z_scalar','twist'):active[SLICES[k]]=p[SLICES[k]]
        active[SLICES['twist'].start]=0
        g[SLICES['pivot_y']][:n]=.25
    else:
        active[:]=0
    for k in ('l','phi'):active[SLICES[k].start]=0
    active[[0,radial//2]]=0
    for i in locked:
        if not isinstance(i,(int,np.integer)) or not 0<=i<SIZE:raise ValueError('Invalid locked coordinate')
        active[i]=0
    return g,p,active

def bounds(p,limits):
    n=p[...,SLICES['l']].sum(-1,keepdim=True)
    t=(torch.arange(25,device=p.device,dtype=p.dtype)/(n-1).clamp_min(1)).clamp(0,1)
    lows=(-.5,.025+.68*(1-t)**1.5,-25*RAD,limits.min_z,-18*RAD,-18*RAD,-.9999)
    highs=(.5,1.2,25*RAD,limits.max_z,18*RAD,18*RAD,.9999)
    def packed(vals):
        return torch.cat([torch.ones_like(v)*x for v,x in zip(p.split(WIDTHS,-1),vals)],-1)
    lo,hi=packed(lows),packed(highs)
    tip=SLICES["phi"].stop-1;lo[...,tip]=-math.pi/2;hi[...,tip]=math.pi/2
    return lo,hi

def max_fraction(base,move,low,high,mask):
    """Largest feasible fraction along a proposed step, for affine constraints."""
    eps=torch.finfo(move.dtype).tiny
    room=torch.where(move>0,high-base,base-low)
    f=torch.where(mask & (move!=0),room/move.abs().clamp_min(eps),1.)
    return f.clamp(0,1).amin(-1,keepdim=True)

def feasible(obs,action,limits):
    """Return next physical geometry and applied physical delta divided by group budget."""
    g,p,m=obs['geometry'],obs['present'],obs['active']
    lo,hi=bounds(p,limits)
    states=[];applied=[]
    for k,sl,budget in zip(NAMES,SLICES.values(),limits.budgets):
        x=g[...,sl];v=p[...,sl].bool()
        a=action[...,sl].clamp(-1,1)*m[...,sl]
        a=a/a.abs().sum(-1,keepdim=True).clamp_min(1)
        if k=='twist':
            full=m[...,sl].bool().all(dim=-1,keepdim=True)
            projected=torch.deg2rad(apply_action(torch.rad2deg(x),a,limit=limits.twist_gap_deg))
            legacy=x+(a*budget).clamp(-3*RAD,3*RAD)
            nxt=torch.where(full,projected,legacy.clamp(lo[...,sl],hi[...,sl]))
            step=(nxt-x)*m[...,sl]
        else:
            step=torch.maximum(torch.minimum(a*budget,hi[...,sl]-x),lo[...,sl]-x)*m[...,sl]
        if k in ('z_scalar','twist'):
            gap=.12 if k=='z_scalar' else limits.twist_gap_deg*RAD
            if k=='twist':step=(x+step).clamp(-10*RAD,10*RAD)-x
            step=step*max_fraction(x.diff(dim=-1),step.diff(dim=-1),-gap,gap,v[...,1:]&v[...,:-1])
        if k=='r':
            count=v.sum(-1,keepdim=True).long()
            j=torch.arange(50,device=x.device)
            opposite=(count-j).remainder(count.clamp_min(1))
            base=x+x.gather(-1,opposite)
            move=step+step.gather(-1,opposite)
            step=step*max_fraction(base,move,limits.min_pair_sum,1.,(j>0)&(2*j<count))
        if k=='pivot_y':
            step=step.clamp(-.04,.04)
            step=step*max_fraction(x.diff(dim=-1),step.diff(dim=-1),-.08,.08,v[...,1:]&v[...,:-1])
        if k=='l':
            bound=limits.chord_slope/(v.sum(-1,keepdim=True)-1).clamp_min(1)
            step=step*max_fraction(x.diff(dim=-1),step.diff(dim=-1),-bound,bound,v[...,1:]&v[...,:-1])
        if k=='phi':
            # Includes the relative tilt at the final station for a bounded cumulative direction.
            cum=x.cumsum(-1);delta=step.cumsum(-1);cap=torch.full_like(x,limits.bend_limit);cap[...,-1]=math.pi/2
            step=step*max_fraction(cum,delta,-cap,cap,v)
        states.append(x+step);applied.append(step/budget)
    return torch.cat(states,-1),torch.cat(applied,-1)

def validate(g,p,limits):
    if g.shape!=(SIZE,) or not np.isfinite(g).all() or np.any(g[p==0]!=0):raise ValueError('Invalid or nonzero padded geometry')
    low,high=(a.numpy() for a in bounds(torch.from_numpy(p),limits))
    idx=p.astype(bool)
    if np.any(g[idx]<low[idx]-1e-6) or np.any(g[idx]>high[idx]+1e-6):raise ValueError('Initial geometry outside bounds')
    n=int(p[SLICES['l']].sum());r=int(p[SLICES['r']].sum());l=g[SLICES['l']][:n]
    if n==25:
        angles=np.rad2deg(g[SLICES['twist']]);
        if np.max(abs(angles))>10.0001 or np.max(abs(np.diff(angles)))>limits.twist_gap_deg+1e-4:raise ValueError('Invalid span-angle envelope')
    ys=g[SLICES['pivot_y']][p[SLICES['pivot_y']].astype(bool)]
    if np.any(abs(np.diff(ys))>.080001):raise ValueError('Adjacent pitch pivots exceed the spanwise limit')
    if abs(l[0]-1)>1e-6:raise ValueError('Root chord must be one')
    idx=np.arange(1,r//2)
    if np.any(g[idx]+g[r-idx]<limits.min_pair_sum-1e-6):raise ValueError('Upper and lower skins cross or fall below the minimum separation')
    if any(abs(g[SLICES[k].start])>1e-6 for k in ('phi',)):raise ValueError('Root bend and twist must be zero')
    if n>1 and np.any(abs(np.diff(l))>limits.chord_slope/(n-1)+1e-6):raise ValueError('Initial taper slope too large')
    if np.any(abs(np.cumsum(g[SLICES['phi']][:n]))>np.r_[np.full(n-1,limits.bend_limit),math.pi/2]+1e-6):raise ValueError('Initial bend too large')

def pack_section(r,l,phi,z_scalar,theta_attk,*,theta=None,attack=0.,mode='3d',root_rotation=0.):
    """Import one generated design. r is dimensionless thickness amplitude.
    theta_attk is local positive-CCW geometry rotation in radians, relative to root_rotation.
    The global inflow angle is specified separately in attack (radians).
    """
    values=[np.asarray(x,dtype=float).reshape(-1) for x in (r,l,phi,z_scalar,theta_attk)]
    r,l,phi,z,angle=values
    if np.any(~np.isfinite(np.concatenate(values))):raise ValueError('Nonfinite design')
    if theta is not None:
        t=np.asarray(theta,dtype=float).reshape(-1)
        if t.size!=r.size or not np.isfinite(t).all():raise ValueError('One finite angle per radius is required')
        # Collapse the repeated 0/2pi seam, then sample the canonical periodic grid.
        tt=np.mod(t,2*np.pi);tt[np.isclose(tt,2*np.pi,atol=1e-6,rtol=0)]=0
        order=np.argsort(tt);tt=tt[order];r=r[order]
        keep=np.r_[True,np.diff(tt)>1e-6]
        if np.any(abs(np.diff(r)[~keep[1:]])>1e-4):raise ValueError('Inconsistent duplicate perimeter values')
        nn=min(50,len(t));nn-=nn%2
        r=np.interp(nodes(nn),tt[keep],r[keep],period=2*np.pi)
    g,p,_=initial(mode,len(r),len(l))
    n=int(p[SLICES['l']].sum())
    if len(l)!=n or len(z)!=n or len(angle) not in (1,n):raise ValueError('Station vectors must match the case')
    if len(phi)==n-1:phi=np.r_[0.,phi]
    if len(phi)!=n:raise ValueError('phi needs n controls with root zero, or n-1 free controls')
    for k,v in zip(NAMES,(r,l,phi,z,-(angle-root_rotation),[attack])):
        g[SLICES[k]][:n if k in ('l','phi','z_scalar','twist') else len(v)]=v
    return tuple(map(float,g))
