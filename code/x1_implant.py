"""X1 thresholds, X2 gradual deaths, in block-resampled US factor returns."""
import io, contextlib, numpy as np, pandas as pd, sys
from joblib import Parallel, delayed
from scipy.special import digamma
from data import panel
Y,post,info=panel("op",36); Z=[]
for c in Y: z=Y[c].dropna().values; Z.append((z-z.mean())/z.std())
def path(g,N,n,L=24):
    o=np.empty((N,n))
    for i in range(n): z=Z[g.integers(len(Z))]; k=N//L+1; s=g.integers(0,len(z),k); o[:,i]=z[((s[:,None]+np.arange(L))%len(z)).ravel()[:N]]
    return o
Hs=np.log([5,10,20,50,100])
def cus(D,s,n=250):   # one path, all thresholds
    g=np.random.default_rng([s,int(100*D)]); d=D/12**.5; N=int(12*40*(Hs[-1]+3)/(D*D/2)/8)+60; y=path(g,N,n); S=np.zeros(n); T=np.full((5,n),float(N))
    for t in range(N):
        S=np.maximum(S+d*d/2-d*y[t],0); T=np.where((T==N)&(S>=Hs[:,None]),t+1,T)
    return T.mean(1)/12,(T==N).mean(1)
def grad(D,lam,G,s,n=250):   # premium starts to fall at tau, linear to zero over G years. Benchmark investor sees the current premium.
    g=np.random.default_rng([s,int(100*D),int(1000*lam)]); N=int(12*(min(6/lam,200)+G)); d=D/12**.5; tau=g.exponential(12/lam,n); t=np.arange(N)[:,None]
    X=(t<tau)*1. if G==0 else np.clip(1-(t-tau)/(12*G),0,1)
    y=d*X+path(g,N,n); p=np.ones(n); c=np.zeros(n); q=np.exp(-lam/12); f=np.zeros(n)
    for k in range(N): c+=.5*d*d*(X[k]-p)**2; l=np.exp(d*y[k]-d*d/2); p=p*l/(p*l+1-p)*q
    return c.mean(),(.5*d*d*(X**2).sum(0)).mean()
Ds=[.2,.3,.4,.5,.7,1.,1.4,2.]
with Parallel(8) as P:
    r1=[]
    for D in Ds:
        a=P(delayed(cus)(D,s) for s in range(16)); m=np.array([x[0] for x in a]); cen=np.array([x[1] for x in a]).max()
        for i,h in enumerate(Hs): r1.append([D,np.exp(h),m[:,i].mean(),m[:,i].mean()*D*D/2,m[:,i].std(ddof=1)/4*D*D/2,h-1+np.exp(-h),cen])
    r2=[]
    for lam in (.053,):
        for D in (.3,.445,.7,1.,1.4):
            for G in (0,2,5,10):
                a=np.array(P(delayed(grad)(D,lam,G,s) for s in range(32))); r=D*D/2/lam; r2.append([lam,D,G,r,a[:,0].mean(),a[:,0].std(ddof=1)/32**.5,np.log(r)+digamma(1+1/r),1-a[:,0].mean()/a[:,1].mean()])
o=pd.DataFrame(r1,columns="drop odds delay cost se theory censored".split()); o.to_csv("../results/x1_thresholds.csv",index=False); print("max censored",o.censored.max())
for h,g in o.groupby("odds"): x=np.log(g["drop"]); print("odds %.0f theory %.2f cost"%(h,g.theory.iloc[0]),g.cost.round(2).tolist(),"elasticity delay %.2f cost %.2f"%(np.polyfit(x,np.log(g.delay),1)[0],np.polyfit(x,np.log(g.cost),1)[0]))
o=pd.DataFrame(r2,columns="lam drop years rho cost se closed kept".split()); o.to_csv("../results/x2_gradual.csv",index=False); print(o.round(3).to_string())
