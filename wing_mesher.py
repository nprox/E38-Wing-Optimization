import torch
from torch.nn.functional import pad

def mesh_indices(L,R,device=None):
    j = torch.arange(R, device=device)
    k = j.roll(-1)

    idx = torch.arange(L*R, device=device).reshape(L,R)
    nxt = idx.roll(-1, dims=1)
    a,b,c,d = idx[:-1], nxt[:-1], idx[1:], nxt[1:]
    sides = torch.stack((torch.stack((a,b,c),-1), torch.stack((b,d,c),-1)), -2)

    jr, kr = (-j)%R, (-k)%R

    cap = torch.cat((torch.stack((j,k,kr),-1)[:(R-1)//2],
                    torch.stack((j,kr,jr),-1)[1:R//2],),dim=0)
    root = cap.flip(-1)
    tip = cap+(L-1)*R
    return {'sides':sides.reshape(-1,3), 'root':root, 'tip':tip}


def mesher(r,l,phi,z_scalars,theta_attk,*,a_2=1.9/2,y=1/9.,chord_length=.22,theta=None):
    B,L = l.shape
    R = r.shape[-1]

    indices = mesh_indices(L,R,r.device)
    if r.ndim==2: r=r[:,None,:]

    attack = torch.as_tensor(theta_attk,device=r.device,dtype=r.dtype)
    if attack.ndim==1: attack=attack[:,None]
    attack = torch.broadcast_to(attack,(B,L))[...,None]

    shift = torch.broadcast_to(torch.as_tensor(y,device=r.device,dtype=r.dtype),(B,L))[...,None]
    scale = l.to(r)[...,None]*chord_length

    if theta is None: theta = 2*torch.pi*torch.arange(R,device=r.device,dtype=r.dtype)/R
    chord = scale*(theta.cos()/2+shift)
    thick = scale*z_scalars.to(r)[...,None]*r*theta.sin()
    c,s = attack.cos(),attack.sin()

    y = c*chord-s*thick
    h = s*chord+c*thick

    center_y, center_h = c*shift*scale, s*shift*scale

    bends, tip = pad(phi[:,-(L-1):].to(r),(1,0)).split((L-1,1),dim=1)
    tilt = (torch.cat((bends,bends[:,-1:]),dim=1)+tip*torch.linspace(0,1,L,device=r.device,dtype=r.dtype))[...,None]
    s_t,c_t = tilt.sin(),tilt.cos()

    h_top = h.amax(dim=-1,keepdim=True)
    below_top = h-h_top
    directions = torch.stack((bends.cos(),bends.sin()),-1)
    ridge = pad(directions.cumsum(dim=1),(0,0,1,0))

    # Constrain the outermost point of every ring, including tilted tips.
    span = torch.as_tensor(a_2,device=r.device,dtype=r.dtype).reshape(-1,1)
    overhang = (-below_top*s_t).amax(dim=-1)
    step = ((span-overhang[:,1:])/ridge[:,1:,0]).amin(dim=1)
    ridge = ridge*step[:,None,None]
    rings = torch.stack((ridge[:,:,0:1]-below_top*s_t, y, \
                         ridge[:,:,1:2]+h_top[:,:1]+below_top*c_t),dim=-1)

    faces = torch.cat((indices['sides'],indices['root'],indices['tip']))
    return rings.reshape(B,L*R,3),faces

def chebychev(x, theta, r):
    if x.dim() == 1:
        x = x[None, ...]

    if r.dim() == 1:
        r = r.reshape(1,-1)
        theta = theta.reshape(1,-1)

    w = torch.ones_like(theta)
    w[...,1::2] *= -1
    w[...,[0,-1]] *= .5

    L = lambda x,j: ((w[:,None,j]/(x[:,:,None]-theta[...,None,j])) / (w[:,None,:]/(x[:,:,None]-theta[...,None,:])).sum(dim=-1,keepdim=True))
    p = lambda x: (lambda j: (L(x,j)*r[:,None,j]).sum(dim=-1))(torch.arange(theta.shape[-1],device=theta.device))

    node = x[:,:,None]==theta[...,None,:]
    j = node.long().argmax(dim=-1)

    out = p(x)
    out[node.any(dim=-1)] = r.gather(1,j)[node.any(dim=-1)]
    return out
