"""Objective-level weighting using shared encoder gradients."""
import torch
from torch import nn


def shared_grad(loss, params, retain=True):
    return torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)


def grad_stats(a,b,eps):
    dot=sum((x.float()*y.float()).sum() for x,y in zip(a,b) if x is not None and y is not None)
    na=sum(x.float().square().sum() for x in a if x is not None)
    nb=sum(y.float().square().sum() for y in b if y is not None)
    device=next(x.device for x in a+b if x is not None)
    dot=torch.as_tensor(dot,device=device); na=torch.as_tensor(na,device=device).sqrt(); nb=torch.as_tensor(nb,device=device).sqrt()
    return dot/(na*nb+eps),na


class ObjectiveWeights(nn.Module):
    def __init__(self,cfg,active,frozen=None):
        super().__init__(); self.cfg=cfg; self.active=active; self.mode=cfg['weight_strategy']
        self.logits=nn.Parameter(torch.zeros(len(active)))
        self.register_buffer('fixed',torch.ones(len(active))/len(active))
        if self.mode=='frozen':
            if frozen is None or len(frozen)!=len(active): raise ValueError('Provide mean weights from an SRMO training run')
            f=torch.tensor(frozen,dtype=torch.float32)
            if (f<0).any() or f.sum()<=0: raise ValueError('Invalid frozen weights')
            self.fixed.copy_(f/f.sum())
        self.opt=torch.optim.Adam([self.logits],lr=cfg['meta_lr']); self.initial=None
    def weights(self):
        if self.mode in ('uniform','frozen','direct','uncertainty'): return self.fixed.detach().clone()
        return torch.softmax(self.logits/self.cfg['weight_temperature'],dim=0).detach()
    def update(self,losses,params,meta_loss=None,mean_reliability=None):
        if self.mode in ('uniform','frozen'): return None
        if self.mode=='uncertainty':
            # Identity, interpolation and memory routes receive the batch mean reliability.
            # Loss-relative magnitudes provide distinct normalized objective weights.
            values=torch.stack([l.detach().abs() for l in losses]).clamp_min(1e-8)
            r=float(mean_reliability); self.fixed.copy_(torch.softmax(-values*(1-r),dim=0)); return None
        gs=[shared_grad(l,params) for l in losses]
        if self.mode=='gradnorm':
            norms=torch.stack([grad_stats(g,g,self.cfg['agreement_eps'])[1] for g in gs]).detach()
            vals=torch.stack([l.detach().abs() for l in losses]).clamp_min(1e-8)
            if self.initial is None: self.initial=vals.clone()
            rate=vals/self.initial; rate=rate/rate.mean()
            w=torch.softmax(self.logits/self.cfg['weight_temperature'],dim=0)
            norm=w*norms; target=(norm.detach().mean()*rate.pow(self.cfg['gradnorm_alpha'])).detach()
            objective=(norm-target).abs().sum(); agreement=None
        else:
            if meta_loss is None: raise ValueError('Source-meta objective required')
            gm=shared_grad(meta_loss,params,retain=False)
            agreement=torch.stack([grad_stats(g,gm,self.cfg['agreement_eps'])[0] for g in gs]).detach()
            if self.mode=='direct':
                if self.cfg['entropy_beta']<=0: raise ValueError('Direct softmax requires positive entropy beta')
                self.fixed.copy_(torch.softmax(agreement/self.cfg['entropy_beta'],dim=0)); return agreement.tolist()
            if self.mode!='srmo': raise ValueError(f'Unknown weighting strategy {self.mode}')
            w=torch.softmax(self.logits/self.cfg['weight_temperature'],dim=0)
            entropy=-(w*w.clamp_min(1e-12).log()).sum()
            objective=-(w*agreement).sum()-self.cfg['entropy_beta']*entropy
        self.opt.zero_grad(); objective.backward(); torch.nn.utils.clip_grad_norm_([self.logits],self.cfg['meta_clip']); self.opt.step()
        return None if agreement is None else agreement.tolist()
