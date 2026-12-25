"""Real-time evaluation: parameters re-estimated each January using data to the previous December only."""
import numpy as np, pandas as pd, sys, json
from joblib import Parallel, delayed
from data import panel; from hmm import *; from theory import V_stop
src,win=sys.argv[1],int(sys.argv[2])
Y,post,info=panel(src,win); yr=Y.index.year.values; y=Y.values; th=info.th.values; ok=post&~np.isnan(y); cum=np.cumsum(ok,0)
first=next(Y0 for Y0 in range(1970,2020) if (cum[yr<Y0][-1]>=60).sum()>=30); years=range(first,2026)
def one(Y0):
    tr_=yr<Y0; te=yr==Y0; upto=yr<=Y0; o=ok[tr_]; v=y[tr_][o]; t=np.broadcast_to(th,y[tr_].shape)[o]; c=(v@t)/(t@t); s2c=np.mean((v-c*t)**2)
    n=te.sum(); F={}; S={}
    for nm,fd in [("filter",False),("filter_fd",True)]:
        (b,pi0,lam,dl,s2),_,_=fit(y[tr_],post[tr_],th,free_delta=fd)
        _,P=filt(y[upto],post[upto],th,b,pi0,lam,dl,s2); p=P[-n:]
        F[nm]=b*th*((1-dl)+dl*p); S[nm]=s2
        age=np.cumsum(post[upto],0)[-n:]-1; ps=(1-pi0)*np.exp(-lam*age)
        F["schedule"+nm[6:]]=b*th*((1-dl)+dl*ps); S["schedule"+nm[6:]]=s2
        if nm=="filter":
            F["p"]=p; S["p"]=1.; F["static_alive"]=np.broadcast_to(b*th,p.shape).copy(); S["static_alive"]=s2
            rho=np.maximum((b*th)**2/s2/(2*lam),.02); pb=np.array([V_stop(r)[1] for r in np.minimum(rho,1e4)])
            Pm=np.where(np.isnan(P),1,P); dead=np.logical_or.accumulate(Pm<pb,axis=0)[-n:]; F["one_shot"]=np.where(dead,0,b*th); S["one_shot"]=s2
            par=[Y0,b,pi0,lam*12,dl,s2,np.median(rho)]
        else: par+=[b,pi0,lam*12,dl,s2]
    F["raw_is"]=np.broadcast_to(th,p.shape).copy(); S["raw_is"]=s2c
    F["const_haircut"]=c*F["raw_is"]; S["const_haircut"]=s2c
    r60=pd.DataFrame(np.where(ok[upto],y[upto],np.nan)).rolling(60,min_periods=12).mean().shift(1).values[-n:]
    F["trail60"]=np.where(np.isnan(r60),F["const_haircut"],r60); S["trail60"]=s2c
    return par,{k:pd.DataFrame(np.where(ok[te],F[k],np.nan),index=Y.index[te],columns=Y.columns) for k in F},S
res=Parallel(-1)(delayed(one)(i) for i in years)
par=pd.DataFrame([r[0] for r in res],columns="year b pi0 lam delta s2 rho_med b_f pi0_f lam_f delta_f s2_f".split()); par.to_csv(f"../results/e2_params_{src}_{win}.csv",index=False)
F={k:pd.concat([r[1][k] for r in res]) for k in res[0][1]}; S={k:np.concatenate([np.full(len(r[1][k]),r[2][k]) for r in res]) for k in F}
idx=F["filter"].index; yy=Y.loc[idx].where(~F["filter"].isna()); T=len(idx)
rng=np.random.default_rng(1); L=24; B=2000
starts=rng.integers(0,T,(B,T//L+1)); BI=((starts[:,:,None]+np.arange(L))%T).reshape(B,-1)[:,:T]
n=yy.notna().sum(axis=1).values
U={k:((F[k]*yy-0.5*F[k]**2).div(S[k],axis=0)).sum(axis=1).values for k in F if k!="p"}
ann=lambda u,i=slice(None):12*u[i].sum(-1)/n[i].sum(-1)
print(f"{src}{win}: eval {idx[0]}..{idx[-1]}, factor-months {n.sum()}, factors {int((yy.notna().sum()>0).sum())}")
print(par.iloc[[0,len(par)//2,-1]].round(3).to_string())
tab=[]
for k in U:
    d=U["filter"]-U[k]; bs=12*d[BI].sum(axis=1)/n[BI].sum(axis=1); bu=12*U[k][BI].sum(axis=1)/n[BI].sum(axis=1)
    x=F[k].values.ravel(); z=yy.values.ravel(); m=~np.isnan(x)&~np.isnan(z); 
    a=(F[k]*yy).sum(axis=1).values; q=(F[k]**2).sum(axis=1).values; sl=a.sum()/q.sum(); sb=a[BI].sum(axis=1)/q[BI].sum(axis=1)
    pf=(F[k]*yy).sum(axis=1)/yy.notna().sum(axis=1); 
    tab.append([k,1e3*ann(U[k]),1e3*bu.std(),1e3*ann(d),*(1e3*np.percentile(bs,[2.5,97.5])),2*min((bs<=0).mean(),(bs>=0).mean()),sl,*np.percentile(sb,[2.5,97.5]),pf.mean()/pf.std()*12**.5])
tab=pd.DataFrame(tab,columns="rule util_x1e3 se filt_minus lo hi pval slope slo shi pf_sharpe".split()); print(tab.round(3).to_string()); tab.to_csv(f"../results/e2_rules_{src}_{win}.csv",index=False)
# calibration by posterior bins
p=F["p"].values.ravel(); a=(yy/ info.th).values.ravel(); w=np.broadcast_to(info.th.values**2,yy.shape).ravel(); m=~np.isnan(p)&~np.isnan(a)
Pm=F["p"].values; YT=(yy*info.th).values; W=np.where(np.isnan(YT),np.nan,info.th.values**2)
edges=[0,.05,.1,.2,.35,.5,.65,.8,.9,1.0001]; print("posterior bin: n, mean p, realised slope on in-sample Sharpe [CI]"); cal=[]
for l,h in zip(edges[:-1],edges[1:]):
    g=(Pm>=l)&(Pm<h)&~np.isnan(YT); A=np.where(g,YT,0).sum(axis=1); Q=np.where(g,W,0).sum(axis=1); s=A.sum()/Q.sum() if g.any() else np.nan
    with np.errstate(all="ignore"): bb=A[BI].sum(axis=1)/Q[BI].sum(axis=1)
    cal.append([l,h,g.sum(),Pm[g].mean() if g.any() else np.nan,s,*np.nanpercentile(bb,[2.5,97.5])]); print("  [%.2f,%.2f) %6d  %.3f  %.3f [%.3f, %.3f]"%tuple(cal[-1]))
pd.DataFrame(cal,columns="lo hi n p slope slo shi".split()).to_csv(f"../results/e2_calib_{src}_{win}.csv",index=False)
pd.to_pickle(dict(F=F,S=S,y=yy,info=info,U=U,n=n),f"../results/e2_{src}_{win}.pkl")
