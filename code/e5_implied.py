"""What gaps between rules SHOULD we see if the theory and the fitted mortality model are right? Real residuals, block-resampled, same panel, same real-time parameters."""
import numpy as np, pandas as pd, sys
from joblib import Parallel, delayed
from data import panel; from rt import *
import rt
S=int(sys.argv[1]); R=pd.read_pickle("../results/e2b_t_op_36.pkl"); PAR,c,years=R["PAR"],R["c"],R["years"]
Y,post,info=panel("op",36); y=Y.values; th=info.th.values; yr=Y.index.year.values; r=post.any(axis=1); y,post,yr=y[r],post[r],yr[r]; ok=post&~np.isnan(y); T=len(y); L=24
b,pi0,lam,dl,s2,nu=PAR[2025]["partial"]; _,P=forward(y,post,th,b,pi0,lam,dl,s2,nu); E=np.where(ok,y-b*th*(1-dl+dl*np.nan_to_num(P)),np.nan); E-=np.nanmean(E,0)
ev=np.isin(yr,years); own=[E[~np.isnan(E[:,j]),j] for j in range(len(th))]; H=np.array([c[q][1] for q in yr[ev]])[:,None]
def sim(s,death=True):
    g=np.random.default_rng(s); I=((g.integers(0,T,T//L+1)[:,None]+np.arange(L))%T).ravel()[:T]; e=E[I].copy()
    for j in range(len(th)): m=np.isnan(e[:,j]); e[m,j]=g.choice(own[j],m.sum())
    N=len(th); life=np.where(g.random(N)<pi0,0,g.exponential(12/lam,N)); X=(np.cumsum(post,0)-1)<life; mu=b*th*(1-dl+dl*X); Yv=np.where(ok,mu+e,np.nan)
    F=positions(Yv,post,th,yr,years,PAR,c); yy=Yv[ev]; n=(~np.isnan(yy)).sum(); F["oracle"]=mu[ev]
    _,Pt=forward(Yv,post,th,b,pi0,lam,dl,s2,nu); F["filter_true_par"]=(b*th*(1-dl+dl*Pt))[ev]
    return {k:12e3*np.nansum((F[k]*yy-.5*F[k]**2)/H)/n for k in F if k!="p"}
D=pd.DataFrame(Parallel(-1)(delayed(sim)(s) for s in range(S))); real=pd.read_csv("../results/e2b_rules_t_op_36.csv").set_index("rule"); out=[]
for k in D:
    if k=="filter_partial": continue
    d=D["filter_partial"]-D[k]; o=real.filt_minus.get(k,np.nan); out.append([k,d.mean(),*np.percentile(d,[2.5,97.5]),o,(d<o).mean() if o==o else np.nan])
out=pd.DataFrame(out,columns="filter_minus model_mean m_lo m_hi realised quantile".split()); out.to_csv("../results/e5_implied.csv",index=False); print(out.round(2).to_string())
print("levels, model mean / realised"); print(pd.concat([D.mean(),D.quantile(.025),D.quantile(.975),real.util],axis=1).round(1).to_string())
