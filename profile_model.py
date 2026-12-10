"""Profile the deployed descriptor encoder, excluding training-only modules."""
import argparse
import time
import torch
from runtime import load_encoder,sync,ResourceMonitor
from config import save_json


def profile(model,cfg,device):
    model.eval(); x=torch.randn(1,3,*cfg['image_size'],device=device)
    amp=cfg['amp'] and device.type=='cuda'
    with torch.inference_mode(),torch.autocast(device_type=device.type,enabled=amp):
        for _ in range(cfg['profile_warmup']): model(x)
        sync(device)
        with ResourceMonitor(device) as mon:
            for _ in range(cfg['profile_steps']): model(x)
            sync(device)
        # PyTorch profiler estimates FLOPs for supported operators only (multiply/add = 2).
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof: model(x)
    return {'parameters_m':sum(p.numel() for p in model.parameters())/1e6,'profiled_gflops_supported_ops':sum(e.flops or 0 for e in prof.key_averages())/1e9,'latency_ms':mon.stats['seconds']*1000/cfg['profile_steps'],'peak_inference_gpu_allocated_gib':mon.stats['peak_gpu_allocated_gib'],'peak_inference_gpu_reserved_gib':mon.stats['peak_gpu_reserved_gib'],'batch_size':1,'warmup':cfg['profile_warmup'],'steps':cfg['profile_steps'],'amp':amp}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint',required=True); p.add_argument('--output',required=True); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); a=p.parse_args(); d=torch.device(a.device); m,c=load_encoder(a.checkpoint,d); result=profile(m,c['config'],d); save_json(a.output,result); print(result)
