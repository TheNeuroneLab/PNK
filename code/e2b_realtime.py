import numpy as np, pandas as pd, sys, json
from joblib import Parallel, delayed
from data import panel; from rt import *
src,win,dist=sys.argv[1],int(sys.argv[2]),sys.argv[3]; tag=f"{dist}_{src.replace(chr(58),chr(95))}_{win}"
Y,post,info=panel(src,win); y=Y.values; th=info.th.values; yr=Y.index.year.values; ok=post&~np.isnan(y); cum=np.cumsum(ok,0)
first=next(q for q in range(max(1970,yr.min()+1),2020) if (cum[yr<q][-1]>=60).sum()>=30); years=list(range(first,yr.max()+1))
jobs=[(q,f) for q in years for f in (False,True)]
R=Parallel(-1)(delayed(fit)(y[yr<q],post[yr<q],th,f,dist=="gauss") for q,f in jobs); PAR={q:{} for q in years}; c={}
for (q,f),r in zip(jobs,R): PAR[q]["full" if f else "partial"]=r
for q in years:
    PAR[q]["pb"],PAR[q]["rho"]=pstar(th,PAR[q]["partial"]); o=ok[yr<q]; v=y[yr<q][o]; t=np.broadcast_to(th,o.shape)[o]; h=(v@t)/(t@t); c[q]=(h,np.mean((v-h*t)**2))
F=positions(y,post,th,yr,years,PAR,c); ev=np.isin(yr,years); yy=np.where(ok[ev],y[ev],np.nan); n=(~np.isnan(yy)).sum(axis=1); T=len(yy); s2=np.array([c[q][1] for q in yr[ev]])[:,None]
rng=np.random.default_rng(1); L=24; B=4000; BI=((rng.integers(0,T,(B,T//L+1))[:,:,None]+np.arange(L))%T).reshape(B,-1)[:,:T]
U={k:12e3*np.nansum((F[k]*yy-.5*F[k]**2)/s2,axis=1) for k in F if k!="p"}; print(tag,"eval",years[0],"N",len(th),"factor-months",n.sum())
pp=pd.DataFrame([[q,*PAR[q]["partial"],PAR[q]["rho"]] for q in years],columns="year b pi0 lam delta s2 nu rho_med".split()); pp.to_csv(f"../results/e2b_params_{tag}.csv",index=False); print(pp.iloc[::6].round(3).to_string())
tab=[]
for k in U:
    d=U["filter_partial"]-U[k]; bs=d[BI].sum(axis=1)/n[BI].sum(axis=1); a=np.nansum(F[k]*yy,axis=1); q=np.nansum(np.where(np.isnan(yy),np.nan,F[k]**2),axis=1); sb=a[BI].sum(axis=1)/q[BI].sum(axis=1)
    pf=a/n; tab.append([k,U[k].sum()/n.sum(),d.sum()/n.sum(),*np.percentile(bs,[2.5,97.5]),min(1,2*min((bs<=0).mean(),(bs>=0).mean())),a.sum()/q.sum(),*np.percentile(sb,[2.5,97.5]),pf.mean()/pf.std()*12**.5])
tab=pd.DataFrame(tab,columns="rule util filt_minus lo hi pval slope slo shi pfSR".split()); tab.to_csv(f"../results/e2b_rules_{tag}.csv",index=False); print(tab.round(3).to_string())
P=F["p"]; W=np.where(np.isnan(yy),np.nan,th**2); cal=[]; b,dl=[np.mean([PAR[q]["partial"][i] for q in yr[ev]]) for i in (0,3)]
for l,h in zip([0,.05,.1,.2,.35,.5,.65,.8,.9],[.05,.1,.2,.35,.5,.65,.8,.9,1.01]):
    g=(P>=l)&(P<h)&~np.isnan(yy); A=np.where(g,yy*th,0).sum(axis=1); Q=np.where(g,W,0).sum(axis=1); f=np.where(g,F["filter_partial"]*th,0).sum()/Q.sum(); bb=A[BI].sum(axis=1)/np.maximum(Q[BI].sum(axis=1),1e-9); cal.append([l,h,g.sum(),P[g].mean(),f,A.sum()/Q.sum(),*np.percentile(bb,[2.5,97.5])])
cal=pd.DataFrame(cal,columns="lo hi n p predicted realised rlo rhi".split()); cal.to_csv(f"../results/e2b_calib_{tag}.csv",index=False); print(cal.round(3).to_string())
last=np.array([P[np.where(~np.isnan(P[:,j]))[0][-1],j] for j in range(len(th))]); print("undecided at last obs (.05<p<.95): %.3f  p<.05: %.3f  p>.95: %.3f"%(((last>.05)&(last<.95)).mean(),(last<=.05).mean(),(last>=.95).mean()))
pd.to_pickle(dict(F=F,yy=yy,PAR=PAR,c=c,years=years,info=info,U=U,n=n,idx=Y.index[ev],last=last,s2=s2),f"../results/e2b_{tag}.pkl")
