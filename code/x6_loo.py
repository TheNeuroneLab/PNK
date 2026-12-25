"""X6 leave one economic category out: detectability, real-time utility gaps, calibration. Restarts from the full-sample optimum of each year; checked against the stored multi-start run."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from data import panel; from rt import *
R=pd.read_pickle("../results/e2b_t_op_36.pkl"); PAR,years,yy0,s2=R["PAR"],R["years"],R["yy"],R["s2"]; Y,post,info=panel("op",36); y=Y.values; th=info.th.values; yr=Y.index.year.values; cat=info["Cat.Economic"]; ev=np.isin(yr,years); ok=post&~np.isnan(y)
lg=lambda p:np.log(p/(1-p)); inv=lambda p:[np.log(p[0]),lg(np.clip(p[1],2e-4,1-3e-3)),np.log(max(p[2],2e-4)),lg(np.clip(p[3],2e-4,1-3e-3)),np.log(p[4]),np.log(p[5]-2)]
def f1(q,m):   # q=last+1 -> whole sample
    tr=yr<q; Yq,Pq,t=y[tr][:,m],post[tr][:,m],th[m]; n=(Pq&~np.isnan(Yq)).sum(); st=inv(PAR[min(q,years[-1])]["partial"]); return unpack(minimize(lambda x:-forward(Yq,Pq,t,*unpack(x,False,False))[0]/n+1e-8*np.sum(np.square(x)),st,method="L-BFGS-B",bounds=[(-9,6)]*6,options=dict(ftol=1e-10)).x,False,False)
big=cat.value_counts().index[:14]; sets={"none":np.ones(len(th),bool)}|{k:(cat!=k).values for k in big}; J=[(k,q) for k in sets for q in years+[years[-1]+1]]
o_=sorted(J,key=lambda z:-z[1]); O=dict(zip(o_,Parallel(-1,batch_size=1)(delayed(f1)(q,sets[k]) for k,q in o_)))
age=np.cumsum(post,0)-1; rng=np.random.default_rng(1); T=len(yy0); L=24; B=4000; BI=((rng.integers(0,T,(B,T//L+1))[:,:,None]+np.arange(L))%T).reshape(B,-1)[:,:T]; rows=[]
for k,m in sets.items():
    F={x:[] for x in ("filter","schedule","never")}
    for q in years:
        b,pi0,lam,dl,v,nu=O[k,q]; up=yr<=q; te=yr==q; _,P=forward(y[up][:,m],post[up][:,m],th[m],b,pi0,lam,dl,v,nu); g=lambda p:b*th[m]*(1-dl+dl*p); F["filter"].append(g(P[-te.sum():])); F["schedule"].append(g((1-pi0)*ex(-lam/12*age[te][:,m]))); F["never"].append(np.broadcast_to(b*th[m],P[-te.sum():].shape))
    F={a:np.vstack(b) for a,b in F.items()}; yy=yy0[:,m]; n=(~np.isnan(yy)).sum(1); U={a:12e3*np.nansum((f*yy-.5*f**2)/s2,1) for a,f in F.items()}; b,pi0,lam,dl,v,nu=O[k,years[-1]+1]; r=[k,(~m).sum(),np.median(12*(dl*b*th[m])**2/v/(2*lam)),lam,np.nansum(F["filter"]*yy)/np.nansum(F["filter"]**2*~np.isnan(yy)),U["filter"].sum()/n.sum()]
    for a in ("never","schedule"): d=U["filter"]-U[a]; r+=[d.sum()/n.sum(),*np.percentile(d[BI].sum(1)/n[BI].sum(1),[2.5,97.5])]
    rows.append(r)
o=pd.DataFrame(rows,columns="dropped n rho lam slope util gnever nlo nhi gsched slo shi".split()); o.to_csv("../results/x6_loo.csv",index=False); print(o.round(3).to_string())
