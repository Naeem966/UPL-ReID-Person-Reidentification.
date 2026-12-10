"""Benchmark split parsing and identity-balanced sampling."""
import csv
import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Sampler
from torchvision import transforms as T


@dataclass(frozen=True)
class Record:
    path: str
    pid: int
    camera: int


def read_split(root, name, split, manifest=None, unlabeled=False):
    root = Path(root).resolve()
    rows = []
    if manifest:
        with open(manifest, newline='') as f:
            for row in csv.DictReader(f):
                if row['split'] == split:
                    rows.append(Record(str(root / row['path']), -1 if unlabeled else int(row['pid']), int(row['camera'])))
    elif name in ('market', 'duke', 'cuhk03'):
        directory = root / {'train':'bounding_box_train','query':'query','gallery':'bounding_box_test'}[split]
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for p in sorted(directory.iterdir()):
            if p.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
            m = re.match(r'^(-?\d+)_c(\d+)', p.name)
            if not m and name == 'cuhk03':
                # Common new-protocol exports use PID_camera_index filenames.
                m = re.match(r'^(\d+)_(\d+)_', p.name)
            if not m: raise ValueError(f'Unrecognized filename {p.name}; use a split manifest')
            pid, camera = map(int, m.groups())
            if pid < 0 or (name == 'market' and pid == 0): continue
            rows.append(Record(str(p), -1 if unlabeled else pid, camera))
    elif name == 'msmt17':
        listing = root / {'train':'list_train.txt','query':'list_query.txt','gallery':'list_gallery.txt'}[split]
        for line in listing.read_text().splitlines():
            if not line.strip(): continue
            rel, pid = line.rsplit(maxsplit=1)
            p = root / rel
            if not p.is_file(): p = root / ('train' if split == 'train' else 'test') / rel
            if not p.is_file(): p = root / ('mask_train_v2' if split == 'train' else 'mask_test_v2') / rel
            parts = Path(rel).stem.split('_')
            if len(parts) < 3: raise ValueError('Use a manifest with explicit MSMT17 camera IDs')
            camera = int(parts[2])
            rows.append(Record(str(p), -1 if unlabeled else int(pid), camera))
    else:
        raise ValueError('Unknown dataset')
    if not rows: raise ValueError(f'Empty {name}/{split} split')
    if len({r.path for r in rows}) != len(rows): raise ValueError('Duplicate image paths in split')
    missing = [r.path for r in rows if not Path(r.path).is_file()]
    if missing: raise FileNotFoundError(missing[0])
    return rows


def source_split(records, fraction, seed):
    ids = np.array(sorted({r.pid for r in records}))
    if len(ids) < 4: raise ValueError('At least four source identities are required')
    ids = np.random.default_rng(seed).permutation(ids)
    n = max(2, min(len(ids)-2, int(len(ids)*fraction)))
    def subset(group):
        mapping = {int(p):i for i,p in enumerate(sorted(group))}
        return [Record(r.path, mapping[r.pid], r.camera) for r in records if r.pid in mapping]
    return subset(ids[:n]), subset(ids[n:]), ids[:n].tolist(), ids[n:].tolist()


def image_transform(cfg, train=False):
    size = tuple(cfg['image_size'])
    ops = [T.Resize(size, interpolation=T.InterpolationMode.BICUBIC)]
    if train:
        ops += [T.RandomHorizontalFlip(), T.Pad(cfg['crop_padding']), T.RandomCrop(size), T.ColorJitter(*cfg['color_jitter'])]
    ops += [T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])]
    if train: ops += [T.RandomErasing(p=cfg['erasing_probability'])]
    return T.Compose(ops)


class ReIDDataset(Dataset):
    def __init__(self, records, transform):
        self.records, self.transform = records, transform
    def __len__(self): return len(self.records)
    def __getitem__(self, index):
        r = self.records[index]
        with Image.open(r.path) as im: image = self.transform(im.convert('RGB'))
        return image, r.pid, r.camera, index


class IdentityBatchSampler(Sampler):
    """Sample P identities and K images, preferring different cameras."""
    def __init__(self, labels, cameras, p, k, seed):
        self.labels, self.cameras = np.asarray(labels), np.asarray(cameras)
        self.groups = {i:np.flatnonzero(self.labels == i) for i in sorted(set(self.labels) - {-1})}
        if len(self.groups) < 2: raise ValueError('At least two eligible identities are required')
        self.p, self.k = min(p, len(self.groups)), k
        self.seed = seed
        self.steps = max(1, int(np.ceil(sum(map(len,self.groups.values()))/(self.p*k))))
    def __len__(self): return self.steps
    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        identities = list(self.groups)
        for _ in range(self.steps):
            batch = []
            for label in rng.choice(identities, self.p, replace=False):
                pool = self.groups[label]
                by_camera = [rng.permutation(pool[self.cameras[pool] == c]).tolist() for c in sorted(set(self.cameras[pool]))]
                rng.shuffle(by_camera)
                picked = []
                while len(picked) < self.k and any(by_camera):
                    for group in by_camera:
                        if group and len(picked) < self.k: picked.append(group.pop())
                if len(picked) < self.k: picked.extend(rng.choice(pool, self.k-len(picked), replace=True).tolist())
                batch.extend(picked)
            yield batch


def loader(dataset, cfg, labels=None, seed=0):
    opts = dict(num_workers=cfg['workers'], pin_memory=torch.cuda.is_available(), generator=torch.Generator().manual_seed(seed))
    if labels is not None:
        return DataLoader(dataset, batch_sampler=IdentityBatchSampler(labels, [r.camera for r in dataset.records], cfg['identities_per_batch'], cfg['instances_per_identity'], seed), **opts)
    return DataLoader(dataset, batch_size=cfg['identities_per_batch']*cfg['instances_per_identity'], shuffle=False, **opts)
