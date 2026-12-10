"""Camera-wise DBSCAN with mutual-nearest complete-link association."""
import numpy as np
from sklearn.cluster import DBSCAN


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True), 1e-12)


def centroids(features, labels):
    return normalize(np.stack([features[labels == i].sum(0) for i in range(int(labels.max())+1)]))


def cluster(features, cameras, cfg):
    x = normalize(features); cameras = np.asarray(cameras)
    if not cfg['camera_clustering']:
        return DBSCAN(eps=cfg['dbscan_eps'], min_samples=cfg['dbscan_min_samples'], metric='cosine', n_jobs=1).fit_predict(x)
    local = []; cam = []; centers = []
    for c in np.unique(cameras):
        idx = np.flatnonzero(cameras == c)
        lab = DBSCAN(eps=cfg['dbscan_eps'], min_samples=cfg['dbscan_min_samples'], metric='cosine', n_jobs=1).fit_predict(x[idx])
        for k in sorted(set(lab)-{-1}):
            members = idx[lab == k]; local.append(members); cam.append(c); centers.append(normalize(x[members].sum(0)))
    y = np.full(len(x), -1, dtype=np.int64)
    if not local: return y
    h = np.stack(centers); cam = np.asarray(cam)
    # Compute cross-camera candidate edges with deterministic tie resolution.
    dist = np.clip(1-h@h.T,0,2)
    zero = np.linalg.norm(h,axis=1)<1e-10
    dist[zero,:]=np.inf; dist[:,zero]=np.inf
    edges = []
    for a in np.unique(cam):
        aa = np.flatnonzero(cam == a)
        for b in np.unique(cam):
            if b <= a: continue
            bb = np.flatnonzero(cam == b); d = dist[np.ix_(aa,bb)]
            ab = d.argmin(1); ba = d.argmin(0)
            for i,j in enumerate(ab):
                if ba[j] == i and d[i,j] <= cfg['association_threshold']:
                    edges.append((float(d[i,j]),int(aa[i]),int(bb[j])))
    parent = list(range(len(local))); members = {i:[i] for i in parent}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for _,i,j in sorted(edges):
        a,b = root(i),root(j)
        if a == b: continue
        left,right = members[a],members[b]
        if set(cam[left]) & set(cam[right]): continue
        if np.max(dist[np.ix_(left,right)]) > cfg['association_threshold']: continue
        parent[b]=a; members[a]=sorted(left+right); del members[b]
    for gid,group in enumerate(sorted(members.values(),key=min)):
        for i in group: y[local[i]]=gid
    return y
