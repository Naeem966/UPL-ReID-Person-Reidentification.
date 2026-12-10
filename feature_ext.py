"""Hybrid DeiT descriptor encoder and alternative backbones."""
import torch
from torch import nn
import torch.nn.functional as F


class ViTFeatureExtractor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        import timm
        self.kind = cfg['backbone']
        self.feature_dim = cfg['feature_dim']
        if self.kind == 'hybrid_deit_small':
            # Residual convolutional stem preserves the input grid for pretrained patch tokens.
            self.stem = nn.Sequential(nn.Conv2d(3,32,3,padding=1), nn.GELU(), nn.Conv2d(32,3,3,padding=1))
            nn.init.zeros_(self.stem[-1].weight); nn.init.zeros_(self.stem[-1].bias)
            name = 'deit_small_patch16_224'
        elif self.kind == 'vit_base':
            self.stem = None; name = 'vit_base_patch16_224'
        elif self.kind == 'resnet50':
            self.stem = None; name = 'resnet50'
        else: raise ValueError(f'Unknown backbone {self.kind}')
        kwargs = {} if self.kind == 'resnet50' else {'img_size':tuple(cfg['image_size'])}
        self.model = timm.create_model(name, pretrained=cfg['pretrained'], num_classes=0, **kwargs)
        dim = self.model.num_features * (1 if self.kind == 'resnet50' else 2)
        self.projection = nn.Linear(dim, self.feature_dim, bias=False)
        self.neck = nn.BatchNorm1d(self.feature_dim)
    def forward(self, x, mc_dropout=0.):
        if self.stem is not None: x = x + self.stem(x)
        if self.kind == 'resnet50':
            h = self.model(x)
        else:
            tokens = self.model.forward_features(x)
            prefix = self.model.num_prefix_tokens
            h = torch.cat([tokens[:,0], tokens[:,prefix:].mean(1)], dim=-1)
        h = self.neck(self.projection(h))
        if mc_dropout: h = F.dropout(h, p=mc_dropout, training=True)
        return F.normalize(h.float(), dim=1)


def optimizer_groups(model, cfg, extra=()):
    stem = list(model.stem.parameters()) if getattr(model,'stem',None) is not None else []
    skip = {id(p) for p in stem}
    groups = [{'params':[p for p in model.parameters() if id(p) not in skip] + list(extra), 'lr':cfg['lr']}]
    if stem: groups.append({'params':stem, 'lr':cfg['stem_lr']})
    return groups
