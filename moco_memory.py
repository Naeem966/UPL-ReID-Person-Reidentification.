"""Cross-camera FIFO memory without a momentum encoder."""
import torch
from torch import nn
import torch.nn.functional as F


class CrossCameraMemory(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg; self.capacity=cfg['queue_capacity']
        self.register_buffer('keys',torch.empty(0,cfg['feature_dim']))
        self.register_buffer('labels',torch.empty(0,dtype=torch.long))
        self.register_buffer('cameras',torch.empty(0,dtype=torch.long))
        self.register_buffer('weights',torch.empty(0))
    @torch.no_grad()
    def clear(self):
        self.keys=self.keys[:0]; self.labels=self.labels[:0]; self.cameras=self.cameras[:0]; self.weights=self.weights[:0]
    @torch.no_grad()
    def enqueue(self,features,labels,cameras,weights):
        valid=labels>=0
        for name,new in [('keys',F.normalize(features.detach().float(),dim=1)),('labels',labels),('cameras',cameras),('weights',weights.detach().float())]:
            setattr(self,name,torch.cat([getattr(self,name),new[valid]],dim=0)[-self.capacity:])
    def forward(self,features,labels,cameras,weights):
        if not len(self.keys): return features.sum()*0
        w=weights.detach().float(); kw=self.weights.detach()
        if not self.cfg['memory_reliability']: w=torch.ones_like(w); kw=torch.ones_like(kw)
        s=F.normalize(features.float(),dim=1)@self.keys.T/self.cfg['temperature']
        pos=(labels[:,None]==self.labels[None,:]) & (labels[:,None]>=0)
        if self.cfg['memory_camera_aware']: pos &= cameras[:,None]!=self.cameras[None,:]
        pos &= w[:,None]*kw[None,:]>self.cfg['memory_gate']
        valid=pos.any(1)
        if not valid.any(): return features.sum()*0
        s=s[valid]; pos=pos[valid]; w=w[valid]
        logk=kw.clamp_min(1e-12).log()[None,:]
        num=torch.logsumexp((s+logk).masked_fill(~pos,-torch.inf),dim=1)
        if self.cfg['memory_objective']=='normalized':
            return (w*(torch.logsumexp(s+logk,dim=1)-num)).mean()
        if self.cfg['memory_objective']=='original':
            return (torch.logsumexp(s,dim=1)-num-w.clamp_min(1e-12).log()).mean()
        raise ValueError('Unknown memory objective')
