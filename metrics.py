"""Standard query/gallery retrieval metrics without re-ranking."""
import numpy as np
import torch
import torch.nn.functional as F


def compute_reid_metrics(query_features, query_labels, query_cameras, gallery_features, gallery_labels, gallery_cameras, chunk_size=256, device=None):
    q=F.normalize(torch.as_tensor(query_features,device=device).float(),dim=1)
    g=F.normalize(torch.as_tensor(gallery_features,device=device).float(),dim=1)
    qid,qcam,gid,gcam=map(np.asarray,(query_labels,query_cameras,gallery_labels,gallery_cameras))
    aps=[]; cmcs=[]
    for start in range(0,len(q),chunk_size):
        order=(q[start:start+chunk_size]@g.T).argsort(dim=1,descending=True,stable=True).cpu().numpy()
        for j,inds in enumerate(order,start):
            keep=(gid[inds]>=0)&~((gid[inds]==qid[j])&(gcam[inds]==qcam[j]))
            matches=gid[inds[keep]]==qid[j]
            hits=np.flatnonzero(matches)
            if not len(hits): continue
            aps.append(np.mean(np.arange(1,len(hits)+1)/(hits+1)))
            cmcs.append([float(hits[0]<k) for k in (1,5,10)])
    if not aps: raise ValueError('No valid queries with cross-camera gallery matches')
    cmc=np.mean(cmcs,axis=0)*100
    return {'mAP':float(np.mean(aps)*100),'Rank-1':float(cmc[0]),'Rank-5':float(cmc[1]),'Rank-10':float(cmc[2]),'valid_queries':len(aps),'total_queries':len(q)}
