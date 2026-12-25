import numpy as np
from rt import *
def loadings(y,t,K,win=120):
    """PC loadings from the window ending at t-1 (real time). Missing -> 0 after requiring 60 obs."""
    Z=y[max(0,t-win):t]; good=(~np.isnan(Z)).sum(0)>=60; Z=np.where(np.isnan(Z),0,Z-np.nanmean(np.where(good,Z,0),0)); Z=Z*good
    u,s,v=np.linalg.svd(Z,full_matrices=False); sc=s[:K]/np.sqrt(len(Z)); return v[:K].T*sc, good
def purge(y,fc,K,t0=60):
    """fc: T x N real-time forecasts of the mean of y. Returns y minus common part of the forecast error."""
    out=y.copy()
    for t in range(t0,len(y)):
        if (t-t0)%12==0: B,good=loadings(y,t,K)
        o=good&~np.isnan(y[t])
        if o.sum()<20: continue
        b=B[o]; e=(y[t]-fc[t])[o]; e=np.clip(e,-6,6); c=np.linalg.solve(b.T@b+1e-6*np.eye(b.shape[1]),b.T@e); out[t,o]=y[t,o]-b@c
    return out
