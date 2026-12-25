"""X4 Weibull hazard shape, X5 heterogeneous hazards. Composite likelihood, Student-t. usage: x4_hazard.py B   (block-weight bootstrap intervals, 24 months)"""
import numpy as np, pandas as pd, sys
from joblib import Parallel, delayed
from data import panel, load; from rt import *
B=int(sys.argv[1]); Y,post,info=panel("op",36); doc=load("op",36)[2].loc[info.index]; y=Y.values; th=info.th.values; r=post.any(1); y,post=y[r],post[r]; ok=post&~np.isnan(y); T=len(y); n=ok.sum(); Y0=np.where(ok,y,0); age=(np.cumsum(post,0)-1)/12.
cd=doc["Cat.Data"]; tstat=info.th*np.sqrt(info.n_is)
G={"common":np.zeros(len(th),int),"data":np.where(cd=="Accounting",0,np.where(cd.isin(["Price","Trading","Options"]),1,2)),"tstat":(tstat>tstat.median()).astype(int).values,"era":(info.SampleEndYear>info.SampleEndYear.median()).astype(int).values}
def ll(x,mode,g):   # x: b,pi0,delta,s2,nu, log lam per group [, log k]
    b,pi0,dl,s2,nu=ex(x[0]),sg(x[1]),sg(x[2]),ex(x[3]),2+ex(x[4]); k=ex(x[-1]) if mode=="weibull" else 1.; lam=ex(np.asarray(x[5:5+g.max()+1]))[g]
    a=b*th; A=dens(Y0-a,s2,nu); D=dens(Y0-(1-dl)*a,s2,nu); M=np.maximum(A,D); A=ex(A-M); D=ex(D-M); p=np.full(len(th),1-pi0); L=np.zeros(T); Q=ex(-lam*(((age+1/12)**k-age**k))) if k!=1. else np.broadcast_to(ex(-lam/12),y.shape)
    for t in range(T): m=p*A[t]+(1-p)*D[t]; L[t]=(np.log(m)+M[t])[ok[t]].sum(); p=np.where(ok[t],p*A[t]/m,p); p=np.where(post[t],p*Q[t],p)
    return L
def fit1(name,s,x0=None):
    g=G["common"] if name=="weibull" else G[name]; w=np.ones(T) if s<0 else np.repeat(np.random.default_rng(s).exponential(size=T//24+1),24)[:T]; w=w/w.mean()
    x0=x0 or [-.1,-.8,1.4,.27,.84]+[-2.9]*(g.max()+1)+([0.] if name=="weibull" else [])
    q=minimize(lambda x:-(w@ll(x,name,g))/n+1e-8*np.sum(np.square(x)),x0,method="L-BFGS-B",bounds=[(-9,6)]*5+[(-9,2)]*(g.max()+1)+([(-2,1.5)] if name=="weibull" else []),options=dict(ftol=1e-10)); return list(q.x)+[-q.fun*n]
names=["common","weibull","data","tstat","era"]
with Parallel(-1) as P:
    E=dict(zip(names,P(delayed(fit1)(k,-1) for k in names))); jobs=[(k,s) for k in names[1:] for s in range(B)]; O=P(delayed(fit1)(k,s,E[k][:-1]) for k,s in jobs)
rows=[]
for k in names[1:]:
    A=np.array([o for (q,s),o in zip(jobs,O) if q==k]); e=E[k]; dl=2*(e[-1]-E["common"][-1])
    if k=="weibull": rows.append([k,"shape",len(th),np.exp(e[-2]),*np.exp(np.percentile(A[:,-2],[2.5,97.5])),dl]); continue
    for i in range(G[k].max()+1):
        m=G[k]==i; rho=lambda x:np.median(12*(sg(x[2])*ex(x[0])*th[m])**2/ex(x[3])/(2*ex(x[5+i]))); rr=[rho(a) for a in A]
        rows.append([k,i,m.sum(),np.exp(e[5+i]),*np.exp(np.percentile(A[:,5+i],[2.5,97.5])),dl,rho(e),*np.percentile(rr,[2.5,97.5])])
    d=A[:,5+G[k].max()]-A[:,5]; rows.append([k,"log ratio last/first",len(th),e[5+G[k].max()]-e[5],*np.percentile(d,[2.5,97.5]),dl])
o=pd.DataFrame(rows,columns="split group n est lo hi lr rho rlo rhi".split()); o.to_csv("../results/x4_hazard.csv",index=False); print(o.round(3).to_string()); print("common",np.round(E["common"],3))
