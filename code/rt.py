"""Real-time rules under Student-t (or Gaussian) mortality model. Shared by e2b (real data) and e5 (simulation)."""
import numpy as np, pandas as pd, sys
from scipy.optimize import minimize
from scipy.special import gammaln
from theory import V_stop
sg=lambda x:1/(1+np.exp(-x)); ex=np.exp
def dens(e,s2,nu):
    if not np.isfinite(nu): return -.5*e*e/s2-.5*np.log(2*np.pi*s2)
    c=s2*(nu-2)/nu; return gammaln((nu+1)/2)-gammaln(nu/2)-.5*np.log(np.pi*nu*c)-(nu+1)/2*np.log1p(e*e/nu/c)
def forward(y,post,th,b,pi0,lam,dl,s2,nu):
    ok=post&~np.isnan(y); Y0=np.where(ok,y,0); a=b*th; A=dens(Y0-a,s2,nu); D=dens(Y0-(1-dl)*a,s2,nu); M=np.maximum(A,D); A=ex(A-M); D=ex(D-M)
    p=np.full(len(th),1-pi0); P=np.full(y.shape,np.nan); LL=0.; q=ex(-lam/12)
    for t in range(len(y)):
        if not post[t].any(): continue
        P[t]=np.where(post[t],p,np.nan); m=p*A[t]+(1-p)*D[t]; LL+=(np.log(m)+M[t])[ok[t]].sum(); p=np.where(ok[t],p*A[t]/m,p); p=np.where(post[t],p*q,p)
    return LL,P
def unpack(x,full,gauss):
    x=list(x); b,pi0,lam=ex(x[0]),sg(x[1]),ex(x[2]); dl=1. if full else sg(x[3]); s2=ex(x[3 if full else 4]); nu=np.inf if gauss else 2+ex(x[-1]); return b,pi0,lam,dl,s2,nu
def fit(y,post,th,full=False,gauss=False):
    n=(post&~np.isnan(y)).sum(); tail=[.25]+([] if gauss else [.9]); d=[] if full else [1.2]; best=None
    for s in ([-.1,-.8,-2.9]+d+tail,[.28,.2,-2.]+d+tail):
        q=minimize(lambda x:-forward(y,post,th,*unpack(x,full,gauss))[0]/n+1e-8*np.sum(np.square(x)),s,method="L-BFGS-B",bounds=[(-9,6)]*len(s),options=dict(ftol=1e-10))
        if best is None or q.fun<best.fun: best=q
    return unpack(best.x,full,gauss)
def positions(y,post,th,yr,years,PAR,c):
    """PAR[Y0]=dict(partial=..,full=..), c[Y0]=(haircut,s2). returns dict of position arrays (eval months x N) in y units (divide by s2)."""
    ok=post&~np.isnan(y); age=np.cumsum(post,0)-1; out={}
    r60=pd.DataFrame(np.where(ok,y,np.nan)).rolling(60,min_periods=12).mean().shift(1).values
    for Y0 in years:
        te=yr==Y0; up=yr<=Y0; n=te.sum(); G={}
        for nm in ("partial","full"):
            b,pi0,lam,dl,s2,nu=PAR[Y0][nm]; _,P=forward(y[up],post[up],th,b,pi0,lam,dl,s2,nu); p=P[-n:]; ps=(1-pi0)*ex(-lam/12*age[te]); f=lambda q:b*th*(1-dl+dl*q)
            G["filter_"+nm]=f(p); G["schedule_"+nm]=f(ps)
            if nm=="partial":
                G["p"]=p; G["never_leave"]=np.broadcast_to(b*th,p.shape)
                pb=PAR[Y0]["pb"]; dead=np.logical_or.accumulate(np.where(np.isnan(P),1,P)<pb,axis=0)[-n:]; G["one_shot"]=np.where(dead,(1-dl)*b*th,b*th)
        G["raw_is"]=np.broadcast_to(th,p.shape); G["const_haircut"]=c[Y0][0]*th*np.ones(p.shape); G["trail60"]=np.where(np.isnan(r60[te]),G["const_haircut"],r60[te])
        for k in G: out.setdefault(k,[]).append(G[k])
    return {k:np.vstack(v) for k,v in out.items()}
def pstar(th,par):
    b,pi0,lam,dl,s2,nu=par; rho=np.clip(12*(dl*b*th)**2/s2/(2*lam),.02,1e4); g=np.geomspace(.02,1e4,40); pb=[V_stop(r)[1] for r in g]; return np.interp(np.log(rho),np.log(g),pb),np.median(rho)
