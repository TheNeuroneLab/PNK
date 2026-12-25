"""Independent check of the closed forms by exact-likelihood simulation in discrete time (all cores)."""
import numpy as np, sys
from joblib import Parallel, delayed
from theory import *
def sim(rho, seed, n=4000, m=None):
    """info time: I=1 => Delta=sqrt2, lam=1/rho."""
    rng=np.random.default_rng(seed); lam=1/rho; D=np.sqrt(2)
    dt=min(0.0025, 0.004*rho); T=9*rho+25; N=int(T/dt)
    tau=rng.exponential(rho,n); p=np.ones(n); _,pb=V_stop(rho)
    alive=np.ones(n,bool); cf=np.zeros(n); vs=np.zeros(n); vf=np.zeros(n); q=np.exp(-lam*dt)
    for k in range(N):
        t=k*dt; X=np.clip((tau-t)/dt,0,1)
        cf+=(X-p)**2*dt; vf+=p*(2*X-p)*dt; vs+=alive*(2*X-1)*dt
        dy=D*X*dt+np.sqrt(dt)*rng.standard_normal(n)
        l=np.exp(D*dy-D*D*dt/2); p=p*l/(p*l+1-p); p*=q
        alive&=p>pb
    return cf.mean(),vf.mean(),vs.mean()
if __name__=="__main__":
    out=[]
    for r in [.1,.5,1,2,5,20]:
        R=np.array(Parallel(-1)(delayed(sim)(r,s) for s in range(16)))
        m,se=R.mean(0),R.std(0,ddof=1)/4
        out.append([r,C_filter(r),m[0],se[0],V_filter(r),m[1],se[1],V_stop(r)[0],m[2],se[2]])
        print("rho %5.1f | C %.4f mc %.4f(%.4f) | V %.4f mc %.4f(%.4f) | Vstop %.4f mc %.4f(%.4f)"%tuple(out[-1]),flush=True)
    np.savetxt("../results/theory_mc.csv",out,delimiter=",",header="rho,C,C_mc,C_se,V,V_mc,V_se,Vstop,Vstop_mc,Vstop_se",comments="")
