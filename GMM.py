"""Posterior, cluster-level and temporal reliability estimation."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import xlogy, softmax, logsumexp
from sklearn.cluster import KMeans
from clustering import centroids, normalize


def posterior_entropy(q):
    return -xlogy(q,q).sum(1)/np.log(q.shape[1])


def aligned_js(q, means, previous):
    if previous is None or len(means) != len(previous['means']): return None
    if q.shape != previous['q'].shape: raise ValueError('Posterior sample order changed')
    i,j = linear_sum_assignment(cdist(means,previous['means']))
    aligned = previous['q'][:,j[np.argsort(i)]]
    m = (q+aligned)/2
    return np.maximum(0, .5*(xlogy(q,q)-xlogy(q,m)+xlogy(aligned,aligned)-xlogy(aligned,m)).sum(1))


class SphericalGMM:
    """Spherical Gaussian mixture with a lower variance bound and k-means initialization."""
    def __init__(self,k,floor,tol,max_iter,seed):
        self.k,self.floor,self.tol,self.max_iter,self.seed=k,floor,tol,max_iter,seed
    def log_prob(self,x):
        d=x.shape[1]
        dist=cdist(x,self.means_,metric='sqeuclidean')
        return np.log(self.priors_)[None,:]-.5*(d*np.log(2*np.pi*self.variances_)[None,:]+dist/self.variances_[None,:])
    def predict_proba(self,x): return softmax(self.log_prob(x),axis=1)
    def fit(self,x):
        n,d=x.shape; rng=np.random.default_rng(self.seed)
        km=KMeans(n_clusters=self.k,n_init=10,random_state=self.seed).fit(x)
        self.means_=km.cluster_centers_.copy()
        responsibilities=np.eye(self.k)[km.labels_]
        last=-np.inf
        for _ in range(self.max_iter):
            mass=responsibilities.sum(0)
            safe=np.maximum(mass,1e-12)
            self.means_=responsibilities.T@x/safe[:,None]
            empty=mass<1e-10
            if empty.any(): self.means_[empty]=x[rng.choice(n,int(empty.sum()),replace=False)]
            self.variances_=np.maximum(self.floor,(responsibilities*cdist(x,self.means_,metric='sqeuclidean')).sum(0)/(d*safe))
            self.variances_[empty]=max(self.floor,float(np.var(x)))
            self.priors_=np.maximum(mass,1e-10); self.priors_/=self.priors_.sum()
            logp=self.log_prob(x); ll=float(logsumexp(logp,axis=1).mean()); responsibilities=softmax(logp,axis=1)
            if abs(ll-last)<self.tol: break
            last=ll
        return self


def fit_reliability(features, labels, cfg, previous=None, mc_probs=None, classifier_probs=None):
    x = normalize(features); labels=np.asarray(labels); valid=labels>=0
    if len(set(labels[valid])) < 2: raise ValueError('Insufficient clusters for adaptation')
    h=centroids(x,labels); k=cfg['gmm_components']
    if len(h)<k and cfg['estimator'] in ('combined','posterior','temporal'):
        if not cfg['allow_variable_k']: raise ValueError(f'{len(h)} clusters cannot fit fixed K={k}; select a smaller K or enable variable K')
        k=len(h)
    estimator=cfg['estimator']
    # The GMM models normalized cluster centroids, never identity labels.
    if estimator in ('combined','posterior','temporal'):
        model=SphericalGMM(k,cfg['gmm_reg_covar'],cfg['gmm_tol'],cfg['gmm_max_iter'],cfg['seed']).fit(h)
        q=model.predict_proba(x); means=model.means_
        post=posterior_entropy(q); rp=np.exp(-cfg['alpha']*post)
        clu=np.zeros(len(x)); clu[valid]=np.array([1-rp[labels==i].mean() for i in range(len(h))])[labels[valid]]
        js=aligned_js(q,means,previous); temporal=np.zeros(len(x)) if js is None else js
        state={'q':q,'means':means}
    else:
        post=clu=temporal=np.zeros(len(x)); state=None; js=None
    if estimator=='combined':
        weights=np.array(cfg['cue_weights'],dtype=float); cues=np.stack([post,clu,temporal])
        if cfg['normalize_cues']:
            cues[1]/=1-np.exp(-cfg['alpha']); cues[2]/=np.log(2)
        if js is None and cfg['missing_history']=='renormalize':
            weights[2]=0; weights/=weights.sum()
        u=weights@cues
    elif estimator=='posterior': u=post
    elif estimator=='temporal': u=temporal
    elif estimator=='uniform': u=np.zeros(len(x))
    elif estimator=='max_probability':
        probs=classifier_probs if classifier_probs is not None else softmax(x@h.T/cfg['prototype_temperature'],axis=1)
        u=1-probs.max(1)
    elif estimator=='prototype':
        probs=softmax(x@h.T/cfg['prototype_temperature'],axis=1)
        u=1-probs[np.arange(len(x)),np.maximum(labels,0)]
    elif estimator=='mc_dropout':
        if mc_probs is None: raise ValueError('MC dropout requires stochastic predictive probabilities')
        u=posterior_entropy(mc_probs)
    else: raise ValueError(estimator)
    w=np.exp(-cfg['alpha']*u); w[~valid]=0
    return {'labels':labels,'weights':w.astype(np.float32),'uncertainty':u,'posterior':post,'cluster':clu,'temporal':temporal,'state':state,'centroids':h}
