"""Evaluate a fixed encoder checkpoint on the standard query/gallery split."""
import argparse
import time
from pathlib import Path
import torch
from data import read_split,ReIDDataset,image_transform,loader
from runtime import load_encoder,extract,ResourceMonitor,sync
from metrics import compute_reid_metrics
from config import save_json


def evaluate(checkpoint,name,root,manifest,device):
    model,ck=load_encoder(checkpoint,device); cfg=ck['config']; model.eval()
    with ResourceMonitor(device) as monitor:
        q=read_split(root,name,'query',manifest); g=read_split(root,name,'gallery',manifest)
        qf,qy,qc=extract(model,loader(ReIDDataset(q,image_transform(cfg)),cfg),device,amp=cfg['amp'])
        gf,gy,gc=extract(model,loader(ReIDDataset(g,image_transform(cfg)),cfg),device,amp=cfg['amp'])
        metrics=compute_reid_metrics(qf,qy,qc,gf,gy,gc,device=device)
    return {**metrics,'retrieval_seconds':monitor.stats['seconds'],**monitor.stats}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint',required=True); p.add_argument('--dataset',required=True,choices=['market','duke','msmt17','cuhk03']); p.add_argument('--root',required=True); p.add_argument('--manifest'); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--output',required=True)
    a=p.parse_args(); result=evaluate(a.checkpoint,a.dataset,a.root,a.manifest,torch.device(a.device)); save_json(a.output,result); print(result)
