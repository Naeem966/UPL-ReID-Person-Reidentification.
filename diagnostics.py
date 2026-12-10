"""Post-hoc pseudo-label quality, reliability quintiles and error detection."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score, silhouette_score, davies_bouldin_score, roc_auc_score, average_precision_score, roc_curve, precision_recall_curve)
from config import save_json
from data import read_split


def majority_mapping(labels,truth):
    mapped=np.empty_like(truth)
    correct=0
    for c in np.unique(labels):
        mask=labels==c; ids,counts=np.unique(truth[mask],return_counts=True)
        mapped[mask]=ids[counts.argmax()]; correct+=counts.max()
    return mapped,float(correct/len(labels))


def compute_diagnostics(labels,truth,weights,uncertainty,features,bins=15):
    keep=labels>=0; labels,truth,weights,uncertainty,features=[a[keep] for a in (labels,truth,weights,uncertainty,features)]
    if not len(labels): raise ValueError('No eligible assignments')
    mapped,purity=majority_mapping(labels,truth); correct=(mapped==truth).astype(float); error=1-correct
    edges=np.linspace(0,1,bins+1); ids=np.clip(np.searchsorted(edges,weights,side='right')-1,0,bins-1)
    ece=0.; calibration=[]
    for b in range(bins):
        mask=ids==b
        if mask.any():
            conf=float(weights[mask].mean()); acc=float(correct[mask].mean()); ece+=mask.mean()*abs(conf-acc)
            calibration.append({'bin':b,'count':int(mask.sum()),'mean_weight':conf,'accuracy':acc})
    groups=np.array_split(np.argsort(-weights,kind='stable'),5)
    quintiles=[{'group':i+1,'eligible_samples':len(g),'correct':int(correct[g].sum()),'mapped_accuracy_pct':float(correct[g].mean()*100) if len(g) else None} for i,g in enumerate(groups)]
    metrics={'eligible_samples':len(labels),'overall_accuracy_pct':float(correct.mean()*100),'error_pct':float(error.mean()*100),'purity':purity,'NMI':float(normalized_mutual_info_score(truth,labels)),'ARI':float(adjusted_rand_score(truth,labels)),'ECE_pct':float(ece*100),'Brier':float(np.mean((weights-correct)**2)),'SC':None,'DBI':None,'AUROC_err':None,'AUPR_err':None,'quintiles':quintiles,'calibration':calibration}
    if 1<len(np.unique(labels))<len(labels):
        metrics.update(SC=float(silhouette_score(features,labels,metric='euclidean')),DBI=float(davies_bouldin_score(features,labels)))
    curves={}
    if len(np.unique(error))==2:
        metrics.update(AUROC_err=float(roc_auc_score(error,uncertainty)),AUPR_err=float(average_precision_score(error,uncertainty)))
        fpr,tpr,_=roc_curve(error,uncertainty); precision,recall,_=precision_recall_curve(error,uncertainty)
        curves={'fpr':fpr.tolist(),'tpr':tpr.tolist(),'precision':precision.tolist(),'recall':recall.tolist()}
    return metrics,curves


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--assignments',required=True); p.add_argument('--dataset',required=True); p.add_argument('--root',required=True); p.add_argument('--manifest'); p.add_argument('--output',required=True); p.add_argument('--bins',type=int,default=15)
    a=p.parse_args(); snap=np.load(a.assignments,allow_pickle=False)
    rows=read_split(a.root,a.dataset,'train',a.manifest); truth={r.path:r.pid for r in rows}
    paths=snap['paths'].tolist()
    if len(paths)!=len(set(paths)): raise ValueError('Duplicate sample paths in snapshot')
    if set(paths)!=set(truth): raise ValueError('Snapshot and target-training split differ')
    y=np.array([truth[x] for x in paths]); metrics,curves=compute_diagnostics(snap['labels'],y,snap['weights'],snap['uncertainty'],snap['features'],a.bins)
    metrics.update(snapshot_epoch=int(snap['epoch']),snapshot_round=int(snap['round']),total_unique_samples=len(paths),curves=curves)
    save_json(a.output,metrics); print({k:v for k,v in metrics.items() if k not in ('quintiles','calibration','curves')})
