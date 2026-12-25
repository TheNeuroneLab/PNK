"""Real-time purged filter. usage: e9_purged.py panel K1,K2,..   panel: us | jkp:<region>"""
import numpy as np, pandas as pd, sys
from joblib import Parallel, delayed
from purge import *
pan,Ks=sys.argv[1],[int(k) for k in sys.argv[2].split(",")]
if pan=="us":
    from data import panel; Y,post,info=panel("op",36)
else:
    from jkp import panel_jkp; Y,post,info=panel_jkp(pan.split(":")[1])
y=Y.values; th=info.th.values; yr=Y.index.year.values; ok=post&~np.isnan(y); cum=np.cumsum(ok,0)
first=next(q for q in range(max(1970,yr.min()+1),2022) if (cum[yr<q][-1]>=60).sum()>=30); last=yr.max(); years=list(range(first,last+1)); ev=np.isin(yr,years)
P1=dict(zip(years,Parallel(-1)(delayed(fit)(y[yr<q],post[yr<q],th) for q in years)))
c={}
for q in years: o=ok[yr<q]; v=y[yr<q][o]; t=np.broadcast_to(th,o.shape)[o]; h=(v@t)/(t@t); c[q]=(h,np.mean((v-h*t)**2))
def fc(par,x,q,upto):  # forecasts through year q
    b,pi0,lam,dl,s2,nu=par; _,P=forward(x[upto],post[upto],th,b,pi0,lam,dl,s2,nu); return b*th*(1-dl+dl*P),P
def zfill(f): return np.where(np.isnan(f),np.nan_to_num(th*0.5)[None,:],f)
def year(q,K):
    up=yr<=q; tr=yr<q; n=(yr==q).sum(); f,_=fc(P1[q],y,q,up)             # plain filter with parameters known at start of q
    x=purge(y[up],zfill(f),K); xt=x[:-n]
    par=fit(xt,post[tr],th); b,pi0,lam,dl,s2,nu=par; _,P=forward(x,post[up],th,*par); age=(np.cumsum(post,0)-1)[yr==q]
    g=lambda p:b*th*(1-dl+dl*p); return g(P[-n:]),g((1-pi0)*ex(-lam/12*age)),f[-n:],par,1-np.nanvar(x[ok[up]])/np.nanvar(y[up][ok[up]]),P[-n:]
yy=np.where(ok[ev],y[ev],np.nan); n=(~np.isnan(yy)).sum(1); T=len(yy); s2=np.array([c[q][1] for q in yr[ev]])[:,None]; hc=np.array([c[q][0] for q in yr[ev]])[:,None]*th
rng=np.random.default_rng(1); L=24; B=4000; BI=((rng.integers(0,T,(B,T//L+1))[:,:,None]+np.arange(L))%T).reshape(B,-1)[:,:T]
u=lambda F:12e3*np.nansum((F*yy-.5*F**2)/s2,axis=1); rows=[]; print(pan,"N",len(th),"eval",first,last,"factor-months",n.sum())
for K in Ks:
    R=Parallel(-1)(delayed(year)(q,K) for q in years); F=[np.vstack([r[i] for r in R]) for i in range(3)]; U=[u(f) for f in F]+[u(hc)]
    a=np.nansum(F[0]*yy,1); q2=np.nansum(np.where(np.isnan(yy),np.nan,F[0]**2),1); sb=a[BI].sum(1)/q2[BI].sum(1)
    print(f"K={K} R2 removed {np.mean([r[4] for r in R]):.2f}  utility purged {U[0].sum()/n.sum():.1f}  slope {a.sum()/q2.sum():.2f} [{np.percentile(sb,2.5):.2f},{np.percentile(sb,97.5):.2f}]  final par",np.round(R[-1][3],3))
    for nm,j in (("schedule(same par)",1),("plain filter",2),("constant haircut",3)):
        d=U[0]-U[j]; bs=d[BI].sum(1)/n[BI].sum(1); r=[pan,K,nm,d.sum()/n.sum(),*np.percentile(bs,[2.5,97.5]),min(1,2*min((bs<=0).mean(),(bs>=0).mean()))]; rows.append(r); print("   minus %-19s %.1f [%.1f,%.1f] p=%.3f"%tuple(r[2:]))
pd.DataFrame(rows,columns="panel K versus gap lo hi p".split()).to_csv(f"../results/e9_{pan.replace(':','_')}.csv",index=False)
