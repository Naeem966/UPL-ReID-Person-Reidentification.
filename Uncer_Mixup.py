"""Reliability-adjusted target-to-target feature interpolation."""
import torch
import torch.nn.functional as F


def uncertainty_adaptive_mixup(features, labels, weights, num_classes, beta, lam=None, perm=None):
    n=len(features); device=features.device
    if perm is None: perm=torch.randperm(n,device=device)
    if lam is None:
        concentration=torch.tensor(beta,device=device)
        lam=torch.distributions.Beta(concentration,concentration).sample((n,))
    lam=torch.as_tensor(lam,device=device,dtype=torch.float32).expand(n).reshape(-1,1)
    weights=weights.detach().float().reshape(-1,1)
    a=lam*weights; b=(1-lam)*weights[perm]
    one=F.one_hot(labels,num_classes).float()
    targets=(a*one+b*one[perm])/(a+b).clamp_min(1e-12)
    return lam*features+(1-lam)*features[perm],targets
