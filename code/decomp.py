"""Split of the price into doubt while alive, A=E int I X(1-p)^2 dt, and late recognition, B=E int I (1-X)p^2 dt.
E[Xp^2]=E[p^3] => B=V-V3, A=rho-2V+V3, V3=E int I p^3 dt=int e^{-at}K3(t)dt, K3(t)=int_0^t q^2 (dp/dr) dr (same change of variables as Theorem 2)."""
import numpy as np, pandas as pd
from scipy import integrate
from scipy.special import digamma
from joblib import Parallel, delayed
def K3(t):
    def f(r):   # e=exp(-(t-r)); q^2 dp/dr = r^2 e /((r+1-e)(1+(r-1)e)^2)
        if r<=0: return 0.
        e=np.exp(-(t-r)); return r*r*e/((r-np.expm1(-(t-r)))*(r*e-np.expm1(-(t-r)))**2)
    pts=sorted({0,t/2,max(t-1,0),max(t-5,0),max(t-np.log(t+1)-2,0),t}); return sum(integrate.quad(f,a,b,limit=200)[0] for a,b in zip(pts[:-1],pts[1:]))
def split(rho):
    a=1/rho; V=np.log(a)-digamma(a); br=[0,1,5,20,60,max(100,5*rho),45*rho+200]   # K3->1 for large t; integrate 1-K3 for accuracy
    d=sum(integrate.quad(lambda t:np.exp(-a*t)*(1-K3(t)),l,h,limit=100)[0] for l,h in zip(br[:-1],br[1:])); V3=rho-d; return rho-2*V+V3,V-V3
def sim(rho,s,n=8000,dt=.004):
    g=np.random.default_rng([s,int(rho*100)]); D=2**.5; tau=g.exponential(rho,n); p=np.ones(n); a=b=0; q=np.exp(-dt/rho)
    for k in range(int((8*rho+12)/dt)):
        f=np.clip((tau-k*dt)/dt,0,1); a+=(f*(1-p)**2).mean()*dt; b+=((1-f)*p**2).mean()*dt; l=np.exp(D*(D*f*dt+dt**.5*g.standard_normal(n))-dt); p=p*l/(p*l+1-p)*q
    return a,b
if __name__=="__main__":
    rows=[]
    for r in (.1,.25,.5,1,1.87,3,5,10,20,50,100):
        A,B=split(r); C=np.log(r)+digamma(1+1/r); rows.append([r,A,B,A/(A+B)]); m=""
        if r in (.5,1.87,5): e=np.array(Parallel(6)(delayed(sim)(r,s) for s in range(24))); m="sim %.4f (%.4f) %.4f (%.4f)"%(e[:,0].mean(),e[:,0].std(ddof=1)/24**.5,e[:,1].mean(),e[:,1].std(ddof=1)/24**.5)
        print(f"rho {r}: alive {A:.4f} dead {B:.4f} sum-C {A+B-C:.1e} share alive {A/(A+B):.3f}",m)
    pd.DataFrame(rows,columns="rho alive dead share".split()).to_csv("../results/decomp.csv",index=False)
