"""Discretisation bias of the MC: same rho, dt halved twice, common number of paths; Richardson limit vs closed form."""
import numpy as np
from joblib import Parallel, delayed
from scipy.special import digamma
def sim(rho,dt,s,n=6000):
    g=np.random.default_rng([s,int(1e6*dt)]); D=2**.5; N=int((8*rho+12)/dt); tau=g.exponential(rho,n); p=np.ones(n); c=np.zeros(n); q=np.exp(-dt/rho)
    for k in range(N):
        X=np.clip((tau-k*dt)/dt,0,1); c+=(X-p)**2*dt; l=np.exp(D*(D*X*dt+dt**.5*g.standard_normal(n))-dt); p=p*l/(p*l+1-p)*q
    return c.mean()
out=[]
with Parallel(6) as P:
    for r in (.5,1.,2.):
        e=[]
        for dt in (.02,.01,.005):
            a=np.array(P(delayed(sim)(r,dt,s) for s in range(24))); e.append((a.mean(),a.std(ddof=1)/24**.5))
        A=np.array([.02,.01,.005]); W=1/np.array([x[1] for x in e])**2; M=np.c_[np.ones(3),A]; cov=np.linalg.inv(M.T@(M*W[:,None])); be=cov@(M.T@(W*np.array([x[0] for x in e])))
        cf=np.log(r)+digamma(1+1/r); out.append([r,cf,*[x[0] for x in e],be[0],cov[0,0]**.5]); print(np.round(out[-1],4),"z=%.2f"%((be[0]-cf)/cov[0,0]**.5),flush=True)
np.savetxt("../results/theory_mc2.csv",out,delimiter=",",header="rho,closed,dt02,dt01,dt005,limit,se",comments="")
