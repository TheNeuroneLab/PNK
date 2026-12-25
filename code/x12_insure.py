"""Filter minus schedule when both use hazard f*lam_hat. Realised (24m block bootstrap) and theory (exact schedule loss, simulated filter loss). usage: src"""
import numpy as np, pandas as pd, sys
from joblib import Parallel, delayed
from data import panel; from rt import *
src=sys.argv[1]; tag=src.replace(":","_"); R=pd.read_pickle(f"../results/e2b_t_{tag}_36.pkl"); PAR,years,yy,H=R["PAR"],R["years"],R["yy"],R["s2"]; Y,post,info=panel(src,36); y=Y.values; th=info.th.values; yr=Y.index.year.values; age=np.cumsum(post,0)-1
n=(~np.isnan(yy)).sum(1); T=len(yy); rng=np.random.default_rng(1); L=24; B=4000; BI=((rng.integers(0,T,(B,T//L+1))[:,:,None]+np.arange(L))%T).reshape(B,-1)[:,:T]; bn=n[BI].sum(1); fs=(.125,.25,.5,1,2,4,8)
def rl(f):
    G=[[],[]]
    for q_ in years:
        b,pi0,lam,dl,s2,nu=PAR[q_]["partial"]; up=yr<=q_; te=yr==q_; _,P=forward(y[up],post[up],th,b,pi0,lam*f,dl,s2,nu); g=lambda p:b*th*(1-dl+dl*p); G[0].append(g(P[-te.sum():])); G[1].append(g((1-pi0)*ex(-lam*f/12*age[te])))
    return [12e3*np.nansum((np.vstack(v)*yy-.5*np.vstack(v)**2)/H,1) for v in G]
A=dict(zip(fs,Parallel(-1)(delayed(rl)(f) for f in fs))); rows=[]
for f in fs:
    d=A[f][0]-A[f][1]; l=[A[f][i]-A[1][i] for i in (0,1)]; bs=d[BI].sum(1)/bn; dd=(d-(A[1][0]-A[1][1]))[BI].sum(1)/bn
    rows.append([f,A[f][0].sum()/n.sum(),A[f][1].sum()/n.sum(),d.sum()/n.sum(),*np.percentile(bs,[2.5,97.5]),(d-(A[1][0]-A[1][1])).sum()/n.sum(),*np.percentile(dd,[2.5,97.5])])
ref=pd.read_csv(f"../results/e2b_rules_t_{tag}_36.csv").set_index("rule").util; assert abs(A[1][0].sum()/n.sum()-ref["filter_partial"])<.05 and abs(A[1][1].sum()/n.sum()-ref["schedule_partial"])<.05,"does not reproduce the main table"
o=pd.DataFrame(rows,columns="f filter schedule gap lo hi dgap dlo dhi".split()); o.to_csv(f"../results/x12_insure_{tag}.csv",index=False); print(src); print(o.round(1).to_string())
if src=="op":
    def s_(rho,s,n=4000,dt=.02,fl=np.array(fs)[:,None]):
        g=np.random.default_rng([s,int(100*rho),5]); tau=g.exponential(rho,n); p=np.ones((len(fs),n)); Z=np.zeros(len(fs)); Q=np.exp(-fl*dt/rho)
        for k in range(int((8*rho+15)/dt)): X=np.clip((tau-k*dt)/dt,0,1); Z+=(X-2*X*p+p*p).mean(1)*dt; l=np.exp(2*X*dt+(2*dt)**.5*g.standard_normal(n)-dt); p=p*l/(p*l+1-p)*Q
        return Z
    Z=np.array(Parallel(-1)(delayed(s_)(1.87,s) for s in range(24))); f=np.array(fs); t=pd.DataFrame(dict(f=f,filter=Z.mean(0),se=Z.std(0,ddof=1)/24**.5,schedule=1.87*(1-2/(1+f)+1/(2*f)))); t.to_csv("../results/x12_theory.csv",index=False); print(t.round(3).to_string())
