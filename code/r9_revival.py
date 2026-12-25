"""Price of not knowing with revival: death rate lam, revival rate eta, Sharpe drop Delta. Rates per year.
Stationary odds density ~ (1+z)^2 z^(c-a-2) exp(-c/z-a z), a=2lam/D^2, c=2eta/D^2."""
import numpy as np
from scipy.special import kve
from scipy import integrate
from joblib import Parallel, delayed
def price(D,lam,eta):
    a,c=2*lam/D**2,2*eta/D**2; nu,x,s=c-a,2*np.sqrt(a*c),np.sqrt(c/a)
    return D*D/2*kve(nu,x)/(kve(nu-1,x)/s+2*kve(nu,x)+s*kve(nu+1,x))      # per year, units 1/gamma
def kept(D,lam,eta): return 1-price(D,lam,eta)/(D*D/2*eta/(lam+eta))
def quad(D,lam,eta):
    a,c=2*lam/D**2,2*eta/D**2; w=lambda y,k:np.exp((c-a-1)*y-c*np.exp(-y)-a*np.exp(y))*(1+np.exp(y))**k
    y=np.linspace(-30,30,400001); g=lambda k:np.trapezoid(np.exp((c-a-1)*y-c*np.exp(-y)-a*np.exp(y)+k*np.log1p(np.exp(y))),y)
    N=np.trapezoid(np.exp((c-a-1)*y-c*np.exp(-y)-a*np.exp(y)+y),y); return D*D/2*N/g(2)
def mc(D,lam,eta,seed,n=400,T=400,dt=1/500):
    g=np.random.default_rng(seed); X=g.random(n)<eta/(lam+eta); p=np.full(n,eta/(lam+eta)); s=0; K=int(T/dt); b=K//10
    for k in range(K):
        dy=D*X*dt+np.sqrt(dt)*g.standard_normal(n); l=np.exp(D*dy-D*D*dt/2); p=p*l/(p*l+1-p); p+=(eta-(lam+eta)*p)*dt
        X=np.where(X,g.random(n)>lam*dt,g.random(n)<eta*dt)
        if k>=b: s+=((X-p)**2).mean()
    return D*D/2*s/(K-b)
if __name__=="__main__":
    from theory import C_filter
    for D,l,e in [(1.,.053,.02),(1.,.053,.18),(.5,.05,.05),(2.,.2,.1)]:
        r=np.array(Parallel(4)(delayed(mc)(D,l,e,s) for s in range(4)))
        print(D,l,e,"formula %.5f quad %.5f mc %.5f (%.5f) kept %.3f"%(price(D,l,e),quad(D,l,e),r.mean(),r.std(ddof=1)/2,kept(D,l,e)),flush=True)
    print("limit eta->0: price per alive episode vs C(rho), U.S. median drop")
    lam=.053; D=np.sqrt(2*lam*1.87)
    for e in (1e-5,1e-4,1e-3,.005,.01,.02,.05,.1,.18): cyc=1/lam+1/e; print("eta %.5f kept %.3f, price per cycle %.3f, C %.3f"%(e,kept(D,lam,e),price(D,lam,e)*cyc,C_filter(1.87)))
