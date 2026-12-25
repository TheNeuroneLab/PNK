"""X10 smoothed deaths and survival curve. X11 regret from wrong hazard and wrong size (simulation) and realised US utility with a scaled hazard."""
import numpy as np, pandas as pd, json
from joblib import Parallel, delayed
from scipy.special import digamma
from data import panel; from rt import *
Y,post,info=panel("op",36); y=Y.values; th=info.th.values; r=post.any(1); y,post=y[r],post[r]; yr=Y.index.year.values[r]; T,N=y.shape
e7=pd.read_csv("../results/e7_partial_op_36.csv",index_col=0).est; b,pi0,lam,dl,s2,nu=[e7[k] for k in ("b","pi0","lam","delta","s2","nu")]
_,P=forward(y,post,th,b,pi0,lam,dl,s2,nu); ok=post&~np.isnan(y); Y0=np.where(ok,y,0); A=dens(Y0-b*th,s2,nu); D=dens(Y0-(1-dl)*b*th,s2,nu); M=np.maximum(A,D); A,D=ex(A-M),ex(D-M); q=ex(-lam/12)
al=np.where(ok,P*A/(P*A+(1-P)*D),P); S=np.full((T,N),np.nan); nxt=np.full(N,np.nan)   # backward smoother
for t in range(T-1,-1,-1):
    pr=al[t]*q; s=np.where(np.isnan(nxt),al[t],nxt+(1-nxt)*al[t]*(1-q)/np.maximum(1-pr,1e-12)); S[t]=np.where(post[t],s,np.nan); nxt=np.where(post[t],s,np.nan)
age=(np.cumsum(post,0)-1)/12; rows=[]
for a in range(0,41): m=post&(age>=a)&(age<a+1/12); rows.append([a,m.sum(),S[m].mean(),P[m].mean(),(1-pi0)*np.exp(-lam*a)])
s=pd.DataFrame(rows,columns="age n smoothed filtered schedule".split()); s.to_csv("../results/x10_survival.csv",index=False); print(s.iloc[::5].round(3).to_string())
Pv=lambda p:np.nanmean(p*(1-p)); print("mean posterior variance of life: real time %.3f, hindsight %.3f, ratio %.2f"%(Pv(P),Pv(S),Pv(S)/Pv(P))); last=S[-1]; print("alive at end:",np.nanmean(last),"sure(<.05 or >.95) real time %.2f hindsight %.2f"%(np.nanmean((P<.05)|(P>.95)),np.nanmean((S<.05)|(S>.95))))
json.dump(dict(ratio=Pv(S)/Pv(P),alive_end=np.nanmean(last),sure_rt=np.nanmean((P<.05)|(P>.95)),sure_h=np.nanmean((S<.05)|(S>.95))),open("../results/x10.json","w"))
# X11 theory: truth rho; investor uses hazard fl*lam and size fd*Delta (for beliefs and position). Info time.
fl=[.25,.5,1/2**.5,1,2**.5,2,4]; fd=[.5,.75,1,1.25,1.5]
def reg(rho,s,n=4000,dt=.02):
    g=np.random.default_rng([s,int(100*rho)]); tau=g.exponential(rho,n); p=np.ones((len(fl),len(fd),n)); L=np.zeros(p.shape[:2]); a=np.array(fl)[:,None,None]; d=np.array(fd)[None,:,None]; Q=np.exp(-a*dt/rho)
    for k in range(int((6*rho+15)/dt)):
        X=np.clip((tau-k*dt)/dt,0,1); L+=(X-2*X*d*p+d*d*p*p).mean(-1)*dt; dR=2*X*dt+(2*dt)**.5*g.standard_normal(n); l=np.exp(d*dR-d*d*dt); p=p*l/(p*l+1-p)*Q   # dR in units with Delta=sqrt2: Delta*dR
    return L
rows=[]
for rho in (1.87,10.):
    Z=np.array(Parallel(-1)(delayed(reg)(rho,s) for s in range(24))); m,se=Z.mean(0),Z.std(0,ddof=1)/24**.5; print("rho",rho,"C",np.log(rho)+digamma(1+1/rho)); print(pd.DataFrame(m,fl,fd).round(3))
    rows+=[[rho,x,z,m[i,j],se[i,j]] for i,x in enumerate(fl) for j,z in enumerate(fd)]
pd.DataFrame(rows,columns="rho fl fd loss se".split()).to_csv("../results/x11_regret.csv",index=False)
R=pd.read_pickle("../results/e2b_t_op_36.pkl"); PAR,years,yy,H=R["PAR"],R["years"],R["yy"],R["s2"]; rows=[]
def rl(f):
    G={"filter":[],"schedule":[]}
    for q_ in years:
        b,pi0,lam,dl,s2,nu=PAR[q_]["partial"]; up=yr<=q_; te=yr==q_; _,Pq=forward(y[up],post[up],th,b,pi0,lam*f,dl,s2,nu); g=lambda p:b*th*(1-dl+dl*p); G["filter"].append(g(Pq[-te.sum():])); G["schedule"].append(g((1-pi0)*ex(-lam*f*age[te])))
    return [f]+[12e3*np.nansum((np.vstack(v)*yy-.5*np.vstack(v)**2)/H)/(~np.isnan(yy)).sum() for v in G.values()]
o=pd.DataFrame(Parallel(-1)(delayed(rl)(f) for f in (.125,.25,.5,.71,1,1.41,2,4,8)),columns=["scale","filter","schedule"]); o.to_csv("../results/x11_realised.csv",index=False); print(o.round(1).to_string())
