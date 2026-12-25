"""X3: same random order of 24-month calendar blocks for every factor's post-sample history. Static types: likelihood invariant. usage: src B"""
import numpy as np, pandas as pd, sys, json
from joblib import Parallel, delayed
from data import panel; from rt import *
src,B=sys.argv[1],int(sys.argv[2]); Y,post,info=panel(src,36); y=Y.values; th=info.th.values; r=post.any(1); y,post=y[r],post[r]; ok=post&~np.isnan(y); T,N=y.shape
V=[y[ok[:,j],j] for j in range(N)]; W=[np.where(ok[:,j])[0]//24 for j in range(N)]; nb=T//24+1; M=max(map(len,V))
pad=np.arange(M)[:,None]<np.array([len(v) for v in V])[None,:]
def stat(s):
    pr=np.arange(nb) if s<0 else np.random.default_rng(s).permutation(nb); Z=np.full((M,N),np.nan)
    if s==-2: pr=pr[::-1]
    for j in range(N): o=np.argsort(pr[W[j]],kind="stable"); Z[:len(o),j]=V[j][o]
    f=lambda x:-forward(Z,pad,th,*unpack(x,False,False))[0]/pad.sum()+1e-8*np.sum(np.square(x))
    q=min((minimize(f,x0,method="L-BFGS-B",bounds=[(-9,6)]*6,options=dict(ftol=1e-10)) for x0 in ([-.1,-.8,-2.9,1.4,.27,.84],[-.3,-.3,-7.,1.4,.27,.84])),key=lambda q:q.fun); return [-q.fun*pad.sum(),*unpack(q.x,False,False)[:4]]
A=np.array(Parallel(-1)(delayed(stat)(s) for s in range(-2,B))); rev,obs,nl=A[0],A[1],A[2:]; p=(1+(nl[:,0]>=obs[0]).sum())/(B+1)
json.dump(dict(obs=0.,diff=(nl[:,0]-obs[0]).tolist(),rev=rev[0]-obs[0],p=p,B=B,par=obs[1:].tolist(),lam_null=nl[:,3].tolist(),rev_par=rev[1:].tolist()),open(f"../results/x3_order_{src.replace(':','_')}.json","w"))
print(src,"actual order ll %.1f; reversed %.1f; permuted minus actual: median %.1f, 95%% %.1f, max %.1f; p=%.4f"%(obs[0],rev[0]-obs[0],*np.percentile(nl[:,0]-obs[0],[50,95,100]),p),"hazard actual %.3f, permuted median %.3f"%(obs[3],np.median(nl[:,3])))
