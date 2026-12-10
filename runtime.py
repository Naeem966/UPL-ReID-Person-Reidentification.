"""Run metadata, descriptor extraction and resource measurements."""
import hashlib
import json
import platform
import threading
import time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import psutil
import torch
from config import save_json


def fingerprint(records):
    h=hashlib.sha256()
    for r in records: h.update(f'{r.path}\t{r.camera}\n'.encode())
    return h.hexdigest()


def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def device_info(device):
    return {'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'device':str(device),'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else None}


class ResourceMonitor:
    def __init__(self,device): self.device=device; self.peak_host=0
    def sample(self):
        p=psutil.Process(); total=0
        for proc in [p]+p.children(recursive=True):
            try: total+=proc.memory_info().rss
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
        self.peak_host=max(self.peak_host,total)
    def __enter__(self):
        sync(self.device)
        if self.device.type=='cuda': torch.cuda.reset_peak_memory_stats(self.device)
        self.stop=threading.Event(); self.sample(); self.start=time.perf_counter()
        def poll():
            while not self.stop.wait(.2): self.sample()
        self.thread=threading.Thread(target=poll,daemon=True); self.thread.start(); return self
    def __exit__(self,*args):
        sync(self.device); self.elapsed=time.perf_counter()-self.start
        self.stop.set(); self.thread.join(); self.sample()
        self.stats={'seconds':self.elapsed,'peak_host_rss_gib':self.peak_host/2**30,'peak_gpu_allocated_gib':None,'peak_gpu_reserved_gib':None}
        if self.device.type=='cuda':
            self.stats.update(peak_gpu_allocated_gib=torch.cuda.max_memory_allocated(self.device)/2**30,peak_gpu_reserved_gib=torch.cuda.max_memory_reserved(self.device)/2**30)


@torch.inference_mode()
def extract(model, batches, device, mc_dropout=0., amp=False):
    training=model.training; model.eval()
    fs=[]; ys=[]; cs=[]; ids=[]
    try:
        for x,y,c,i in batches:
            with torch.autocast(device_type=device.type,enabled=amp and device.type=='cuda'):
                f=model(x.to(device),mc_dropout=mc_dropout)
            fs.append(f.float().cpu()); ys.append(y); cs.append(c); ids.append(i)
    finally: model.train(training)
    indices=torch.cat(ids); order=indices.argsort()
    if not torch.equal(indices[order],torch.arange(len(indices))): raise ValueError('Extraction requires exactly one descriptor per dataset index')
    return torch.cat(fs)[order],torch.cat(ys)[order],torch.cat(cs)[order]


def append_jsonl(path, data):
    with open(path,'a') as f: f.write(json.dumps(data,allow_nan=False)+'\n')


def save_checkpoint(path,model,cfg,**extra):
    torch.save({'encoder':model.state_dict(),'config':cfg,**extra},path)


def load_encoder(path,device):
    from feature_ext import ViTFeatureExtractor
    ck=torch.load(path,map_location='cpu',weights_only=True)
    cfg=dict(ck['config']); cfg['pretrained']=False
    model=ViTFeatureExtractor(cfg).to(device); model.load_state_dict(ck['encoder'],strict=True)
    return model,ck
