from pathlib import Path
import json,os
import torch
from safetensors import safe_open
from safetensors.torch import save_file,load_file
from wing_score import VERSION

names=('actor','critic1','critic2')
architecture='catlayer-absSoft-155-152'

def load_weights(model,folder):
    for name,net in zip(names,model.net):
        f=Path(folder)/(name+'.safetensors')
        if not f.is_file():raise ValueError(f'Missing weights file {f}')
        try:net.load(f)
        except RuntimeError as e:raise ValueError(f'{f} is incompatible with {architecture}') from e
    model.target.load_state_dict(model.net.state_dict())

def export(model,folder):
    folder.mkdir(exist_ok=True)
    for name,net in zip(names,model.net):
        tmp=folder/(name+'.tmp')
        net.save(tmp)
        os.replace(tmp,folder/(name+'.safetensors'))

def save(folder,model,state,rng):
    # All the tensors and the cursor advance in one rename.
    tensors={'rng':torch.get_rng_state()}
    meta=dict(version=2,architecture=architecture,objective=VERSION,run=state,random=rng.bit_generator.state)
    for name,module in [('online',model.net),('target',model.target)]:
        tensors.update({name+'.'+k:v.detach().cpu().contiguous() for k,v in module.state_dict().items()})
    for name,opt in [('actor',model.actor),('critic',model.critic)]:
        d=opt.state_dict()
        meta[name]=d['param_groups']
        for i,moments in d['state'].items():
            for key,t in moments.items():
                tensors[f'{name}.{i}.{key}']=t.detach().cpu().contiguous().clone()
    tmp=folder/'checkpoint.tmp'
    save_file(tensors,str(tmp),metadata={'state':json.dumps(meta,allow_nan=False)})
    os.replace(tmp,folder/'checkpoint.safetensors')

def read(folder):
    with safe_open(str(folder/'checkpoint.safetensors'),framework='pt') as f:
        meta=json.loads(f.metadata()['state'])
    if meta.get('version')!=2 or meta.get('architecture')!=architecture or meta.get('objective')!=VERSION:
        raise ValueError(f'Incompatible checkpoint for {architecture} and {VERSION}. Start a new run with another name.')
    return meta

def restore(folder,model,rng):
    meta=read(folder)
    tensors=load_file(str(folder/'checkpoint.safetensors'))
    for name,module in [('online',model.net),('target',model.target)]:
        module.load_state_dict({k.split('.',1)[1]:v for k,v in tensors.items() if k.startswith(name+'.')})
    for name,opt in [('actor',model.actor),('critic',model.critic)]:
        params={}
        for k,v in tensors.items():
            if k.startswith(name+'.'):
                _,i,key=k.split('.')
                params.setdefault(int(i),{})[key]=v
        opt.load_state_dict(dict(state=params,param_groups=meta[name]))
    torch.set_rng_state(tensors['rng'])
    rng.bit_generator.state=meta['random']
    return meta['run']
