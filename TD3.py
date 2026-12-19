from safetensors.torch import save_file, load_file
from torch import nn
import torch
import copy
import numpy as np
from torch.nn import functional as F
from environment import D,width,mask as active,project,objective

LIFT,DRAG,SCORE=D,D+1,D+2
n_state=D+3

def expand(v):
    return torch.repeat_interleave(torch.tensor(v,dtype=torch.float32),torch.tensor(width))

offset=expand([.06,.85,0.,1.,0.,.12,.95])
scale=expand([.09,.25,.14,.25,.09,.18,.375])

def inputs(g,lift,drag):
    if np.shape(g)!=(D,):raise ValueError(f'Expected {D} geometry entries')
    return np.r_[g,lift,drag,objective(lift,drag)].astype('f')

def features(s):
    if s.ndim!=2 or s.size(1)!=n_state:raise ValueError(f'Expected (B,{n_state}) states')
    g=(s[:,:D]-offset.to(s))/scale.to(s)
    return torch.cat((g,s[:,D:]/s.new_tensor([40.,5.,1.5])),dim=-1)

def ceiling(s):
    return 1-s[:,SCORE:SCORE+1]

"""
Model: ChatGPT 6.2 Sol Extra-High
How can I add safetensor saving and loading a neural network through safetensors?

\begin{response}
"""
class td3module(nn.Module):
    def save(self,path):
        state = {k:v.detach().cpu().contiguous() for k,v in self.state_dict().items()}
        save_file(state,str(path))

    def load(self,path):
        self.load_state_dict(load_file(str(path)))
        return self
# \end{response}

class catlayer(nn.Module):
    def __init__(self,n_in,n_out, **kw):
        super().__init__()
        n_abs = n_out//4
        self.n_relu = n_out-n_abs
        self.layer = nn.Linear(n_in,n_out, **kw)
        self.w = nn.Parameter(self.layer.weight.new_full((n_abs,),.15,))

    def forward(self,x):
        ReLU, AbsReLU = self.layer(x).split((self.n_relu,self.w.numel()),dim=-1)
        return torch.cat((ReLU.relu(),(AbsReLU.abs()-self.w).relu()),dim=-1)

class absSoft(nn.Module):
    def __init__(self, hidden, out, mask=None, **kw):
        super().__init__()
        self.dense = nn.Linear(hidden, out, **kw)
        self.w = None if out==1 else nn.Parameter(self.dense.weight.new_full(
            (out,), torch.tensor(out**-.5).expm1().log())) # log invert for softplus
        self.min = out**-2
        self.register_buffer('mask',mask,persistent=False)

    def forward(self, x):
        v = self.dense(x)
        if self.w is None:
            return v.tanh()
        W = nn.functional.softplus(self.w).clamp_min(self.min)
        z=v.abs()*W
        if self.mask is not None:z=z.masked_fill(~self.mask.to(v.device),-torch.inf)
        return v.tanh()*z.softmax(dim=-1)

class actor(td3module):
    specs = {
        'r': (100,50),
        'l': (50,25),
        'phi': (50,25),
        'z_scalar': (50,25),
        'theta_local': (50,25),
        'theta_abs': (5,1),
        'a_2': (5,1),
    }

    def __init__(self,n_state=n_state, **kw):
        super().__init__()
        self.head_sizes = tuple(out for _,out in self.specs.values())
        self.action_dim = sum(self.head_sizes)
        if self.head_sizes!=width:raise ValueError('Action groups disagree with the environment')

        self.body = nn.Sequential(catlayer(n_state,250, **kw),catlayer(250,250, **kw),catlayer(250,150, **kw))
        self.heads = nn.ModuleDict({
            name:nn.Sequential(catlayer(150,hidden, **kw),absSoft(hidden,out,mask, **kw))
            for (name,(hidden,out)),mask in zip(self.specs.items(),active.split(width))
        })

    def forward(self,s,mask=None):
        x = self.body(features(s))
        a = torch.cat(tuple(net(x) for net in self.heads.values()),dim=-1)
        return a if mask is None else a*torch.as_tensor(mask).to(a)

    def unpack_action(self,a):
        return dict(zip(self.specs,a.split(self.head_sizes,dim=-1)))

class critic(td3module):
    def __init__(self,n_state=n_state,n_action=D, **kw):
        super().__init__()
        self.net = nn.Sequential(catlayer(n_state+n_action,250, **kw),catlayer(250,250, **kw),nn.Linear(250,1, **kw))

    def forward(self,s,a):
        if a.shape!=(len(s),D):raise ValueError(f'Expected (B,{D}) actions')
        v=self.net(torch.cat((features(s),a),dim=-1))
        return ceiling(s)-F.softplus(v)

class TD3:
    def __init__(self):
        self.net=nn.ModuleList([actor(),critic(),critic()])
        self.target=copy.deepcopy(self.net).requires_grad_(False)
        self.actor=torch.optim.Adam(self.net[0].parameters(),lr=5e-5)
        self.critic=torch.optim.Adam(self.net[1:].parameters(),lr=2e-4)

    def update(self,s,a,t,noise,step):
        actor,q1,q2=self.net
        target,tq1,tq2=self.target
        with torch.no_grad():
            r=t[:,SCORE:SCORE+1]-s[:,SCORE:SCORE+1]
            _,ap=project(t[:,:D],target(t)+noise)
            y=r+.95*torch.minimum(tq1(t,ap),tq2(t,ap))
            y=torch.minimum(y,ceiling(s))
            _,pi=project(s[:,:D],actor(s))

        self.critic.zero_grad(set_to_none=True)
        loss=0
        for q in (q1,q2):
            v=q(s,a)
            loss=loss+F.smooth_l1_loss(v,y,beta=.2)
            loss=loss+.3*(q(s,pi)-v.detach()-.10).relu().square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net[1:].parameters(),1.,error_if_nonfinite=True)
        self.critic.step()

        if step%2==0:
            q1.requires_grad_(False)
            self.actor.zero_grad(set_to_none=True)
            raw=actor(s)
            _,act=project(s[:,:D],raw)
            bc=(act-a).square().sum(1).mean()
            bound=(raw[:,-1]-act[:,-1].detach()).square().mean()
            loss_a=-q1(s,act).mean()+.08*bc+.05*bound
            loss_a.backward()
            nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
            self.actor.step()
            q1.requires_grad_(True)
            with torch.no_grad():
                for p,b in zip(self.target.parameters(),self.net.parameters()):p.lerp_(b,.005)
        return float(loss.detach())
