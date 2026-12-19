"""Angles in degrees. States entering advance must already satisfy the envelope."""
import torch

def head(logits):
    return logits.tanh()*logits.abs().softmax(-1)

def apply_action(old,action,limit=2,cap=10,step=3,budget=25.,eta=None):
    # limit is degrees per 1/24 half-span, including for nonuniform stations.
    if eta is None:eta=torch.linspace(0,1,old.shape[-1],device=old.device,dtype=old.dtype)
    dist=24*limit*(eta[:,None]-eta[None,:]).abs()
    proposal=(old+(budget*action/action.abs().sum(-1,keepdim=True).clamp_min(1)).clamp(-step,step)).clamp(-cap,cap)
    # Midpoint of the lower and upper Lipschitz envelopes. Leaves feasible fields unchanged.
    top=(proposal.unsqueeze(-2)-dist).amax(-1)
    bot=(proposal.unsqueeze(-2)+dist).amin(-1)
    delta=(top+bot)*.5-old
    scale=(budget/delta.abs().sum(-1,keepdim=True).clamp_min(1e-8)).clamp_max(1)
    scale=torch.minimum(scale,(step/delta.abs().amax(-1,keepdim=True).clamp_min(1e-8)).clamp_max(1))
    return old+scale*delta
