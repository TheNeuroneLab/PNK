"""Checks of the extension theorems by simulation that does not use the derivations. Time unit: 2/Delta^2 years, so Delta^2/2=1 and mean life = rho."""
import numpy as np, pandas as pd, sys
from joblib import Parallel, delayed
from scipy.special import digamma, polygamma, gammaln, gammainc
C=lambda r:np.log(r)+digamma(1+1/r); H=lambda r:1-polygamma(1,1+1/r)/r
def crra(r,g):  # price under power utility
    a=1/r; return (np.log1p((g-1)*r/g)-np.log(r)-g*(gammaln(1+a)-gammaln(1+a-1/g)))/(g-1)
def paths(rho,s,n,dt,mult=6):
    """log l_t under P (drift +1 while alive, -1 after) on a grid; returns tau, log l"""
    g=np.random.default_rng([s,int(1000*rho)]); tau=g.exponential(rho,n); N=int((mult*rho+25)/dt); t=np.arange(N)*dt
    f=np.clip((tau-t[:,None])/dt,0,1); inc=(2*f-1)*dt+(2*dt)**.5*g.standard_normal((N,n)); return tau,np.vstack([np.zeros(n),np.cumsum(inc,0)]),np.arange(N+1)*dt
def one(rho,s,n=400,dt=.01):
    tau,l,t=paths(rho,s,n,dt); a=1/rho; w=np.exp(-a*t[:-1])-np.exp(-a*t[1:]); f=.5*(np.exp(l[:-1])+np.exp(l[1:]))*w[:,None]; F=np.cumsum(f,0); S=np.exp(-a*t[1:])[:,None]
    Lt=F+S*np.exp(l[1:]); p=S*np.exp(l[1:])/Lt; L=Lt[-1]           # L at the end of the record
    X=np.clip((tau-t[:-1][:,None])/dt,0,1); cz=1-(F-f/2)/L           # smoothed: P(alive in cell | full record)
    pf=np.vstack([np.ones(n),p[:-1]]); causal=((X*(1-pf)**2+(1-X)*pf**2).sum(0)*dt).mean(); hind=((X*(1-cz)**2+(1-X)*cz**2).sum(0)*dt).mean()
    return np.r_[np.log(L).mean(),np.log(L).var(),(L<1).mean(),causal,hind]
def power(rho,g,s,n=400,dt=.01):
    """E under the no-premium law of L^(1/g): paths have drift -1 throughout"""
    r=np.random.default_rng([s,int(1000*rho),7]); N=int((6*rho+25)/dt); t=np.arange(N+1)*dt; l=np.vstack([np.zeros(n),np.cumsum(-dt+(2*dt)**.5*r.standard_normal((N,n)),0)])
    a=1/rho; w=np.exp(-a*t[:-1])-np.exp(-a*t[1:]); L=(.5*(np.exp(l[:-1])+np.exp(l[1:]))*w[:,None]).sum(0)+np.exp(-a*t[-1]+l[-1]); return [(L**(1/k)).mean() for k in g]
if __name__=="__main__":
    R=64; rows=[]
    with Parallel(8) as P:
        for r in (.5,1.,1.87,5.,10.):
            a=1/r; m=np.array(P(delayed(one)(r,s) for s in range(R))); e=m.mean(0); se=m.std(0,ddof=1)/R**.5
            th=[np.log(a)-digamma(a),polygamma(1,a),1-gammainc(a,a),C(r),H(r)]; rows+= [[r,k,t,x,y] for k,t,x,y in zip(("mean log L","var log L","P(L<1)","real-time price","hindsight price"),th,e,se)]
            G=(2,5,10); q=np.array(P(delayed(power)(r,G,s) for s in range(R)))
            for i,g in enumerate(G):
                x=lambda v:np.log1p((g-1)*r/g)/(g-1)-g/(1-g)*np.log(v); rows.append([r,f"power g={g}",crra(r,g),x(q[:,i].mean()),abs(g/(1-g))*q[:,i].std(ddof=1)/R**.5/q[:,i].mean()])
    o=pd.DataFrame(rows,columns="rho what theory sim se".split()); o["z"]=(o.sim-o.theory)/o.se; o.to_csv("../results/x_theory_ext.csv",index=False); print(o.round(4).to_string())
    print("limit g->1:",crra(1.87,1.0001),C(1.87)); print("g*price:",{g:[round(float(g*crra(r,g)),3) for r in (.5,1.87,5,20,100)] for g in (1.0001,2,3,5,10,50)},"C",[round(float(C(r)),3) for r in (.5,1.87,5,20,100)])
