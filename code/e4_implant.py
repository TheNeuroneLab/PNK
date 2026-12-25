"""Implant deaths in real factor returns: own demeaned monthly returns, block-resampled, plus a known premium that dies at a known date."""
import numpy as np, pandas as pd, sys
from joblib import Parallel, delayed
from scipy.special import digamma
from data import panel
SRC=sys.argv[1] if len(sys.argv)>1 else "op"; Y,post,info=panel(SRC,36); Z=[]
for c in Y: z=Y[c].dropna().values; Z.append((z-z.mean())/z.std())
def path(g,N,n,L=24,gauss=False):
    if gauss: return g.standard_normal((N,n))
    o=np.empty((N,n)); 
    for i in range(n):
        z=Z[g.integers(len(Z))]; k=N//L+1; s=g.integers(0,len(z),k); o[:,i]=z[((s[:,None]+np.arange(L))%len(z)).ravel()[:N]]
    return o
def filtcost(D,lam,seed,gauss):   # annual Sharpe drop D, annual hazard lam
    g=np.random.default_rng(seed); n=250; N=int(12*min(6/lam,200)); d=D/12**.5; tau=g.exponential(12/lam,n); X=(np.arange(N)[:,None]<tau).astype(float)
    y=d*X+path(g,N,n,gauss=gauss); p=np.ones(n); c=np.zeros(n); q=np.exp(-lam/12)
    for t in range(N):
        c+=.5*d*d*(X[t]-p)**2; l=np.exp(d*y[t]-d*d/2); p=p*l/(p*l+1-p)*q
    return c.mean()
def cus(D,h,seed,gauss):
    g=np.random.default_rng(seed); n=250; d=D/12**.5; N=int(12*40*(h+3)/(D*D/2)/8)+60; y=path(g,N,n,gauss=gauss); S=np.zeros(n); T=np.full(n,N*1.)
    for t in range(N): S=np.maximum(S+d*d/2-d*y[t],0); T=np.where((T==N)&(S>=h),t+1,T)
    return T.mean()/12
J=[]; Ds=[.2,.3,.4,.5,.7,1.,1.4,2.]; R=16; h=np.log(20)
with Parallel(4) as P:
    out=[]
    for G in (True,False):
        for D in Ds:
            a=np.array(P(delayed(cus)(D,h,s,G) for s in range(R))); out.append(["cusum","gauss" if G else "real",D,np.nan,a.mean(),a.mean()*D*D/2,a.std(ddof=1)/R**.5*D*D/2,h-1+np.exp(-h)])
            for lam in (.05,.13):
                a=np.array(P(delayed(filtcost)(D,lam,s,G) for s in range(R))); r=D*D/2/lam; out.append(["filter","gauss" if G else "real",D,lam,np.nan,a.mean(),a.std(ddof=1)/R**.5,np.log(r)+digamma(1+1/r)])
o=pd.DataFrame(out,columns="rule noise drop lam delay_y cost se theory".split()); o.to_csv("../results/e4_implant.csv" if SRC=="op" else f"../results/e4_implant_{SRC[4:]}.csv",index=False); q=o[(o.rule=="filter")&(o.noise=="real")].copy(); q["rho"]=q["drop"]**2/2/q.lam; q["excess"]=q.cost/q.theory-1; print(SRC,"filter excess over closed form:",[(round(a,2),round(b,2)) for a,b in zip(q.rho,q.excess)])
for G in ("gauss","real"):
    c=o[(o.rule=="cusum")&(o.noise==G)]; x=np.log(c["drop"]); print(G,"elasticity of delay %.3f, of cost %.3f"%(np.polyfit(x,np.log(c.delay_y),1)[0],np.polyfit(x,np.log(c.cost),1)[0]))
