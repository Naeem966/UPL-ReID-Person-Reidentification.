"""Identity and metric-learning objectives."""
import torch
import torch.nn.functional as F


def identity_loss(logits,labels,weights):
    return (F.cross_entropy(logits.float(),labels,reduction='none')*weights.detach()).mean()


def triplet_loss(features,labels,weights,margin):
    d=torch.cdist(features.float(),features.float(),p=2)
    positive=(labels[:,None]==labels[None,:]) & ~torch.eye(len(labels),dtype=torch.bool,device=labels.device)
    negative=labels[:,None]!=labels[None,:]
    valid=positive.any(1)&negative.any(1)
    if not valid.any(): return features.sum()*0
    hardest=d.masked_fill(~positive,-torch.inf).max(1).values[valid]
    nearest=d.masked_fill(~negative,torch.inf).min(1).values[valid]
    return (F.relu(hardest-nearest+margin)*weights.detach()[valid]).mean()


def soft_cross_entropy(logits,targets):
    return -(targets*F.log_softmax(logits.float(),dim=1)).sum(1).mean()
