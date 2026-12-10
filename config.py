"""Configuration loading and deterministic random state."""
import json
import random
from pathlib import Path
import numpy as np
import torch


def load_config(path=None, overrides=None):
    cfg = json.loads((Path(__file__).parent / 'configs/default.json').read_text())
    for update in (json.loads(Path(path).read_text()) if path else {}, overrides or {}):
        unknown = set(update) - set(cfg)
        if unknown:
            raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
        cfg.update(update)
    if cfg['gmm_components'] < 2 or cfg['alpha'] <= 0:
        raise ValueError('GMM requires K >= 2 and alpha > 0')
    if len(cfg['cue_weights']) != 3 or min(cfg['cue_weights']) < 0 or not np.isclose(sum(cfg['cue_weights']), 1):
        raise ValueError('Cue weights must form a simplex')
    if cfg['memory_objective'] not in ('original','normalized'):
        raise ValueError('Unknown memory objective')
    if cfg['weight_strategy'] not in ('srmo','uniform','direct','frozen','gradnorm','uncertainty'):
        raise ValueError('Unknown objective weighting strategy')
    if cfg['missing_history'] not in ('zero','renormalize'):
        raise ValueError('Unknown missing-history policy')
    if not 0 <= cfg['corruption'] <= 1 or not 0 < cfg['source_train_fraction'] < 1:
        raise ValueError('Invalid fraction')
    for key in ('queue_capacity','cluster_interval','meta_interval','profile_steps','identities_per_batch','instances_per_identity','source_epochs','adapt_epochs'):
        if cfg[key] < 1: raise ValueError(f'{key} must be positive')
    for key in ('mixup_beta','temperature','weight_temperature','prototype_temperature'):
        if cfg[key] <= 0: raise ValueError(f'{key} must be positive')
    if cfg['identities_per_batch'] < 2 or cfg['instances_per_identity'] < 2:
        raise ValueError('Batch-hard training requires P >= 2 and K >= 2')
    return cfg


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
