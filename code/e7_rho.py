"""Block-bootstrap CI for the detectability ratio and the captured share (Student-t). usage: src win B full|partial"""
import numpy as np, pandas as pd, sys, json
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import digamma
from data import panel; from rt import *
src,win,B,spec=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; full=spec=="full"
Y,post,info=panel(src,win); y=Y.values; th=info.th.values; r=post.any(axis=1); y,post=y[r],post[r]; T=len(y); ok=post&~np.isnan(y)
def wll(x,w):
    b,pi0,lam,dl,s2,nu=unpack(x,full,False); Y0=np.where(ok,y,0); a=b*th; A=dens(Y0-a,s2,nu); D=dens(Y0-(1-dl)*a,s2,nu); M=np.maximum(A,D); A=ex(A-M); D=ex(D-M); p=np.full(len(th),1-pi0); L=0; q=ex(-lam/12)
    for t in range(T):
        m=p*A[t]+(1-p)*D[t]; L+=w[t]*(np.log(m)+M[t])[ok[t]].sum(); p=np.where(ok[t],p*A[t]/m,p); p=np.where(post[t],p*q,p)
    return -L/ok.sum()+1e-8*np.sum(np.square(x))
def go(s):
    w=np.ones(T) if s<0 else np.repeat(np.random.default_rng(s).exponential(size=T//24+1),24)[:T]; w=w/w.mean(); x0=[-.1,-.8,-2.9]+([] if full else [1.4])+[.27,.84]
    b,pi0,lam,dl,s2,nu=unpack(minimize(wll,x0,args=(w,),method="L-BFGS-B",bounds=[(-9,6)]*len(x0),options=dict(ftol=1e-9)).x,full,False)
    rj=12*(dl*b*th)**2/s2/(2*lam); rho=np.median(rj); k=lambda r:1-(np.log(r)+digamma(1+1/r))/r; return [b,pi0,lam,dl,s2,nu,(12*np.median(th)**2)**.5*b*dl/s2**.5,rho,k(np.maximum(rho,1e-3)),*np.percentile(rj,[10,90])]
A=np.array(Parallel(-1)(delayed(go)(s) for s in range(-1,B))); nm="b pi0 lam delta s2 nu sharpe_lost rho_med kappa_med rho_p10 rho_p90".split()
o=pd.DataFrame({"est":A[0],"lo":np.percentile(A[1:],2.5,0),"hi":np.percentile(A[1:],97.5,0)},index=nm); o.to_csv(f"../results/e7_{spec}_{src.replace(':','_')}_{win}.csv"); print(src,win,spec,"N",len(th)); print(o.round(3).T.to_string())
