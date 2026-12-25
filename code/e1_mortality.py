import numpy as np, pandas as pd, sys, json
from joblib import Parallel, delayed
from data import panel; from hmm import *
src,win=sys.argv[1],int(sys.argv[2]); B=int(sys.argv[3])
Y,post,info=panel(src,win); y=Y.values; th=info.th.values
rows=post.any(1); y=y[rows]; post=post[rows]
print(src,"N",len(info),"post obs",int((post&~np.isnan(y)).sum()),"median IS ann Sharpe %.2f"%(np.median(th)*12**.5))
ok=post&~np.isnan(y)
k=np.cumsum(ok,0); 
for lo,hi in [(1,36),(37,72),(73,120),(121,180),(181,240),(241,480)]:
    m=ok&(k>=lo)&(k<=hi); R=(np.where(m,y,0).sum(0)/np.maximum(m.sum(0),1))
    u=m.sum(0)>0; print(f"  post months {lo}-{hi}: pooled slope y on in-sample Sharpe = {(np.where(m,y,0)*th).sum()/(m*th**2).sum():.3f}  n={u.sum()}")
def rep(p): b,pi0,lam,dl,s2=p; return dict(b=b,pi0=pi0,lam_ann=lam*12,delta=dl,s2=s2)
def boot(s,fd,x0):
    g=np.random.default_rng(s); T=len(y); L=24; w=np.zeros(T)
    # weighted month-block bootstrap (keeps each factor's time order intact)
    nb=T//L+1; ww=np.repeat(g.exponential(size=nb),L)[:T]; w=ww/ww.mean()
    return list(rep(fit(y,post,th,w=w,free_delta=fd,x0=x0)[0]).values())
out={}
for name,fd in [("full_death",False),("free_delta",True)]:
    p,ll,x=fit(y,post,th,free_delta=fd); r=rep(p)
    bs=np.array(Parallel(-1)(delayed(boot)(s,fd,x) for s in range(B))); 
    out[name]=dict(est=r,ll=ll,lo=dict(zip(r,np.percentile(bs,2.5,0))),hi=dict(zip(r,np.percentile(bs,97.5,0))))
    print(name,"ll %.2f"%ll,{k:round(v,4) for k,v in r.items()}); print("   CI",{k:(round(out[name]['lo'][k],3),round(out[name]['hi'][k],3)) for k in r})
# benchmarks: constant shrink (no death), zero
s2=lambda e:np.mean(e**2); v=y[ok]; t=np.broadcast_to(th,y.shape)[ok]; c=(v@t)/(t@t)
l0=lambda e:-0.5*len(e)*(np.log(2*np.pi*s2(e))+1)
out["const"]=dict(c=c,ll=l0(v-c*t)); out["zero"]=dict(ll=l0(v)); print("constant haircut c=%.3f ll %.2f | zero ll %.2f"%(c,out['const']['ll'],out['zero']['ll']))
json.dump(out,open(f"../results/e1_{src}_{win}.json","w"),indent=1,default=float)
