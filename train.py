"""Source-supervised training followed by unlabeled target adaptation."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.special import softmax
from config import load_config,seed_all,save_json
from data import read_split,source_split,image_transform,ReIDDataset,loader
from feature_ext import ViTFeatureExtractor,optimizer_groups
from clustering import cluster,centroids,normalize
from GMM import fit_reliability
from Uncer_Mixup import uncertainty_adaptive_mixup
from moco_memory import CrossCameraMemory
from loss import identity_loss,triplet_loss,soft_cross_entropy
from srmo import ObjectiveWeights
from runtime import ResourceMonitor,extract,append_jsonl,save_checkpoint,fingerprint,device_info,sync


def scheduler(opt,cfg):
    return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,T_0=cfg['restart_epochs'],T_mult=cfg['restart_multiplier'],eta_min=cfg['min_lr'])


def optimize(loss, optimizers, scaler):
    for o in optimizers: o.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    for o in optimizers: scaler.step(o)
    scaler.update()


def pretrain(model,train_records,cfg,device,out):
    ds=ReIDDataset(train_records,image_transform(cfg,True))
    labels=[r.pid for r in train_records]
    head=nn.Linear(cfg['feature_dim'],len(set(labels))).to(device)
    opt=torch.optim.AdamW(optimizer_groups(model,cfg,head.parameters()),weight_decay=cfg['weight_decay'])
    sched=scheduler(opt,cfg); scaler=torch.cuda.amp.GradScaler(enabled=cfg['amp'] and device.type=='cuda')
    with ResourceMonitor(device) as monitor:
        for epoch in range(1,cfg['source_epochs']+1):
            model.train(); head.train(); start=time.perf_counter(); total=0.
            batches=loader(ds,cfg,labels,cfg['seed']+epoch)
            for step,(x,y,_,_) in enumerate(batches):
                x,y=x.to(device),y.to(device)
                with torch.autocast(device_type=device.type,enabled=scaler.is_enabled()):
                    f=model(x); w=torch.ones(len(y),device=device)
                    loss=identity_loss(head(f),y,w)+triplet_loss(f,y,w,cfg['triplet_margin'])
                optimize(loss,[opt],scaler); sched.step(epoch-1+(step+1)/len(batches)); total+=float(loss.detach())
            sync(device); append_jsonl(out/'source_log.jsonl',{'epoch':epoch,'loss':total/len(batches),'seconds':time.perf_counter()-start})
        save_checkpoint(out/'source_final.pt',model,cfg,stage='source',epoch=cfg['source_epochs'])
    save_json(out/'source_cost.json',monitor.stats)


def refresh(model,dl,device,cfg,previous,round_index,previous_head=None):
    f,_,cams=extract(model,dl,device,amp=cfg['amp']); x=f.numpy(); cams=cams.numpy()
    labels=cluster(x,cams,cfg); h=centroids(normalize(x),labels) if labels.max()>=1 else None
    if h is None: raise ValueError('Clustering yielded fewer than two identities')
    mc_probs=None; classifier_probs=None
    if cfg['estimator']=='mc_dropout':
        mc_probs=np.zeros((len(x),len(h)),dtype=np.float32)
        for _ in range(cfg['mc_passes']):
            ff,_,_=extract(model,dl,device,mc_dropout=cfg['mc_dropout'],amp=cfg['amp'])
            for start in range(0,len(x),256):
                mc_probs[start:start+256]+=softmax(ff[start:start+256].numpy()@h.T/cfg['prototype_temperature'],axis=1).astype(np.float32)/cfg['mc_passes']
    if cfg['estimator']=='max_probability' and previous_head is not None:
        with torch.no_grad(): classifier_probs=torch.cat([torch.softmax(previous_head(chunk.to(device)),dim=1).cpu() for chunk in f.split(256)]).numpy()
    rel=fit_reliability(x,labels,cfg,previous,mc_probs=mc_probs,classifier_probs=classifier_probs)
    # Corrupt assignments after reliability computation, without using target identities.
    eligible=np.flatnonzero(labels>=0); rng=np.random.default_rng(cfg['seed']+round_index)
    if cfg['corruption']:
        n=int(len(eligible)*cfg['corruption']); selected=rng.choice(eligible,n,replace=False)
        labels=labels.copy(); labels[selected]=(labels[selected]+rng.integers(1,len(h),n))%len(h)
    rel['labels']=labels; rel['features']=x; rel['cameras']=cams
    return rel


def adapt(model,target_records,meta_records,cfg,device,out,frozen=None):
    if any(r.pid!=-1 for r in target_records): raise ValueError('Target training records must be unlabeled')
    target_eval=ReIDDataset(target_records,image_transform(cfg)); target_train=ReIDDataset(target_records,image_transform(cfg,True))
    target_extract=loader(target_eval,cfg,seed=cfg['seed'])
    meta_ds=ReIDDataset(meta_records,image_transform(cfg,True)); meta_labels=[r.pid for r in meta_records]
    meta_head=nn.Linear(cfg['feature_dim'],len(set(meta_labels))).to(device)
    meta_opt=torch.optim.Adam(meta_head.parameters(),lr=cfg['meta_lr'])
    opt=torch.optim.AdamW(optimizer_groups(model,cfg),weight_decay=cfg['weight_decay']); sched=scheduler(opt,cfg)
    scaler=torch.cuda.amp.GradScaler(enabled=cfg['amp'] and device.type=='cuda')
    memory=CrossCameraMemory(cfg).to(device)
    active=['ce','triplet']+(['mix'] if cfg['mixup'] else [])+(['memory'] if cfg['memory'] else [])
    weights=ObjectiveWeights(cfg,active,frozen).to(device); params=tuple(p for p in model.parameters() if p.requires_grad)
    previous=None; head=None; iteration=0; round_index=0
    with ResourceMonitor(device) as monitor:
        for epoch in range(1,cfg['adapt_epochs']+1):
            start=time.perf_counter()
            if epoch==1 or epoch%cfg['cluster_interval']==0:
                round_index+=1; tick=time.perf_counter()
                rel=refresh(model,target_extract,device,cfg,previous,round_index,head)
                previous=rel['state']; labels=rel['labels']; rel_w=rel['weights']
                head=nn.Linear(cfg['feature_dim'],int(labels.max())+1).to(device)
                head_opt=torch.optim.AdamW(head.parameters(),lr=opt.param_groups[0]['lr'],weight_decay=cfg['weight_decay'])
                memory.clear()
                np.savez_compressed(out/'assignments.npz',**{k:rel[k] for k in ('labels','weights','uncertainty','posterior','cluster','temporal','features','cameras')},paths=np.array([r.path for r in target_records]),epoch=epoch,round=round_index)
                append_jsonl(out/'clustering_log.jsonl',{'epoch':epoch,'clusters':int(labels.max())+1,'eligible':int((labels>=0).sum()),'seconds':time.perf_counter()-tick})
            sample_labels=labels.copy()
            if cfg['hard_filter']: sample_labels[rel_w<cfg['hard_filter_threshold']]=-1
            batches=loader(target_train,cfg,sample_labels,cfg['seed']+epoch)
            meta_batches=loader(meta_ds,cfg,meta_labels,cfg['seed']+epoch); meta_iter=iter(meta_batches)
            model.train(); head.train(); total=0.
            for step,(images,_,cams,idx) in enumerate(batches):
                iteration+=1; x=images.to(device); cams=cams.to(device)
                y=torch.as_tensor(labels[idx.numpy()],device=device,dtype=torch.long)
                w=torch.as_tensor(rel_w[idx.numpy()],device=device,dtype=torch.float32)
                ones=torch.ones_like(w); identity_w=w if cfg['identity_reliability'] else ones
                with torch.autocast(device_type=device.type,enabled=scaler.is_enabled()):
                    f=model(x); losses=[identity_loss(head(f),y,identity_w),triplet_loss(f,y,identity_w,cfg['triplet_margin'])]
                    if cfg['mixup']:
                        mf,my=uncertainty_adaptive_mixup(f,y,w if cfg['mixup_reliability'] else ones,head.out_features,cfg['mixup_beta'])
                        losses.append(soft_cross_entropy(head(mf),my))
                    if cfg['memory']: losses.append(memory(f,y,cams,w))
                current=weights.weights(); objective=sum(a*b for a,b in zip(current,losses))
                agreement=None
                if iteration%cfg['meta_interval']==0 and cfg['weight_strategy'] not in ('uniform','frozen'):
                    ml=None
                    if cfg['weight_strategy'] in ('srmo','direct'):
                        try: mx,my,_,_=next(meta_iter)
                        except StopIteration: meta_iter=iter(meta_batches); mx,my,_,_=next(meta_iter)
                        mx,my=mx.to(device),my.to(device)
                        # Do not update encoder batch-normalization state with meta samples.
                        model.eval(); mf=model(mx); model.train()
                        meta_opt.zero_grad(set_to_none=True)
                        torch.nn.functional.cross_entropy(meta_head(mf.detach()),my).backward(); meta_opt.step()
                        ml=identity_loss(meta_head(mf),my,torch.ones(len(my),device=device))+triplet_loss(mf,my,torch.ones(len(my),device=device),cfg['triplet_margin'])
                    agreement=weights.update(losses,params,meta_loss=ml,mean_reliability=w.mean())
                optimize(objective,[opt,head_opt],scaler)
                if cfg['memory']: memory.enqueue(f,y,cams,w)
                sched.step(epoch-1+(step+1)/len(batches)); head_opt.param_groups[0]['lr']=opt.param_groups[0]['lr']
                if iteration%cfg['meta_interval']==0:
                    append_jsonl(out/'weight_log.jsonl',{'iteration':iteration,'epoch':epoch,'weights':dict(zip(active,weights.weights().tolist())),'agreements':agreement})
                total+=float(objective.detach())
            sync(device); append_jsonl(out/'adapt_log.jsonl',{'epoch':epoch,'loss':total/len(batches),'seconds':time.perf_counter()-start})
            print(f'Adaptation {epoch}/{cfg["adapt_epochs"]}: loss={total/len(batches):.4f}',flush=True)
        save_checkpoint(out/'target_final.pt',model,cfg,stage='target',epoch=cfg['adapt_epochs'])
    save_json(out/'adapt_cost.json',monitor.stats)


def run(args):
    cfg=load_config(args.config,dict(args.override or [])); seed_all(cfg['seed'])
    device=torch.device(args.device); out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    source=read_split(args.source_root,args.source,'train',args.source_manifest)
    tr,meta,tr_ids,meta_ids=source_split(source,cfg['source_train_fraction'],cfg['seed'])
    target=read_split(args.target_root,args.target,'train',args.target_manifest,unlabeled=True)
    save_json(out/'config.json',cfg); save_json(out/'run.json',{'source':args.source,'target':args.target,'source_train_ids':tr_ids,'source_meta_ids':meta_ids,'source_order_sha256':fingerprint(tr),'meta_order_sha256':fingerprint(meta),'target_order_sha256':fingerprint(target),'environment':device_info(device)})
    model=ViTFeatureExtractor({**cfg,'pretrained':False} if args.source_checkpoint else cfg).to(device)
    if args.source_checkpoint:
        ck=torch.load(args.source_checkpoint,map_location='cpu',weights_only=True)
        for k in ('backbone','image_size','feature_dim','seed','source_train_fraction'):
            if ck['config'][k]!=cfg[k]: raise ValueError(f'Source checkpoint configuration mismatch: {k}')
        origin=Path(args.source_checkpoint).parent/'run.json'
        source_run=json.loads(origin.read_text())
        if source_run['source_order_sha256']!=fingerprint(tr): raise ValueError('Source checkpoint sample order mismatch')
        model.load_state_dict(ck['encoder']); save_json(out/'source_cost.json',json.loads((origin.parent/'source_cost.json').read_text()))
    else: pretrain(model,tr,cfg,device,out)
    if not args.source_only:
        frozen=json.loads(Path(args.frozen_weights).read_text()) if args.frozen_weights else None
        adapt(model,target,meta,cfg,device,out,frozen)
        sc=json.loads((out/'source_cost.json').read_text()); ac=json.loads((out/'adapt_cost.json').read_text())
        save_json(out/'training_cost.json',{'total_hours':(sc['seconds']+ac['seconds'])/3600,'adaptation_minutes_per_epoch':ac['seconds']/cfg['adapt_epochs']/60,**{k:max(sc[k],ac[k]) if sc[k] is not None and ac[k] is not None else None for k in ('peak_host_rss_gib','peak_gpu_allocated_gib','peak_gpu_reserved_gib')}})


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for role in ('source','target'):
        p.add_argument('--'+role,choices=['market','duke','msmt17','cuhk03'],required=True)
        p.add_argument('--'+role+'-root',required=True); p.add_argument('--'+role+'-manifest')
    p.add_argument('--config'); p.add_argument('--output',required=True); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--source-checkpoint'); p.add_argument('--source-only',action='store_true'); p.add_argument('--frozen-weights')
    def override(x):
        k,v=x.split('=',1); return k,json.loads(v)
    p.add_argument('--override',type=override,action='append',help='KEY=JSON_VALUE'); return p


if __name__=='__main__': run(parser().parse_args())
