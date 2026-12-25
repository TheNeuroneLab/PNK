import numpy as np
from joblib import Parallel, delayed
from scipy.special import digamma
C=lambda r:np.log(r)+digamma(1+1/r)
def sim(rho,R2,s,n=4000,dt=.005):
    """time unit: Delta^2/2=1. Observe y and common shock; filter on y - common."""
    g=np.random.default_rng(s); D=2**.5; N=int((8*rho+12)/dt); tau=g.exponential(rho,n); p=np.ones(n); c=np.zeros(n); q=np.exp(-dt/rho); v=1-R2
    for k in range(N):
        X=np.clip((tau-k*dt)/dt,0,1); c+=(X-p)**2*dt; e=D*X*dt+(v*dt)**.5*g.standard_normal(n); l=np.exp((D*e-dt)/v); p=p*l/(p*l+1-p)*q
    return c.mean()
for r in (1.,1.87,5.):
    for R2 in (.3,.6):
        a=np.array(Parallel(6)(delayed(sim)(r,R2,s) for s in range(12))); print(f"rho {r} R2 {R2}: theory {(1-R2)*C(r/(1-R2)):.4f} mc {a.mean():.4f} ({a.std(ddof=1)/12**.5:.4f})  no hedge {C(r):.4f}")
