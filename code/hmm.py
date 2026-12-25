"""Mortality model. After sample end: y = th*(1-delta*(1-X)) + e, e~N(0,s2); alive at start w.p. 1-pi0; monthly hazard lam."""
import numpy as np
from scipy.optimize import minimize
def filt(Y,post,th,b,pi0,lam,delta,s2=1.0,full=False):
    """Vectorised forward filter. Y,post: TxN. P[t,j]=P(alive at t | data to t-1). ll weights returned per month."""
    T,N=Y.shape; a=b*th; d=(1-delta)*a; q=np.exp(-lam)
    p=np.full(N,1-pi0); LL=np.zeros((T,N)); P=np.full((T,N),np.nan)
    ok=post&~np.isnan(Y); Y0=np.where(ok,Y,0.0)
    la=np.exp(-(Y0-a)**2/(2*s2)); ld=np.exp(-(Y0-d)**2/(2*s2))
    for t in range(T):
        pt=post[t]
        if not pt.any(): continue
        P[t]=np.where(pt,p,np.nan); m=p*la[t]+(1-p)*ld[t]
        LL[t]=np.where(ok[t],np.log(m),0); p=np.where(ok[t],p*la[t]/m,p); p=np.where(pt,p*q,p)
    LL-=0.5*np.log(2*np.pi*s2)*ok
    return LL,P
tr=lambda x,fd:(np.exp(x[0]),1/(1+np.exp(-x[1])),np.exp(x[2]),1.0 if fd is None else 1/(1+np.exp(-x[3])))
def fit(Y,post,th,w=None,free_delta=False,b_fixed=None,x0=None):
    """MLE of (b,pi0,lam_monthly,delta); s2 = profile variance approx 1 estimated in the loop's last coordinate."""
    ok=post&~np.isnan(Y); W=np.ones(len(Y)) if w is None else w
    fd=True if free_delta else None
    def un(x):
        b,pi0,lam,dl=tr(x,fd); return (b if b_fixed is None else b_fixed),pi0,lam,dl,np.exp(x[-1])
    def f(x):
        b,pi0,lam,dl,s2=un(x); LL,_=filt(Y,post,th,b,pi0,lam,dl,s2)
        return -(W@LL.sum(1))/ok.sum() + 1e-7*np.sum(np.square(x))
    starts=[x0] if x0 is not None else [np.r_[0,-1,np.log(1/120),([1.] if free_delta else []),0.1],np.r_[-.3,-2,np.log(1/300),([0.] if free_delta else []),0.1]]
    best=min((minimize(f,s,method="L-BFGS-B",bounds=[(-3,1.5),(-8,6),(-12,0)]+([(-5,8)] if free_delta else [])+[(-1,1.5)]) for s in starts),key=lambda r:r.fun)
    return un(best.x),-best.fun*ok.sum(),best.x
