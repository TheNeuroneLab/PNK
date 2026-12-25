"""Price for any lifetime distribution: I = E ln( l_tau / int f(s) l_s ds ), simulated. Info time (Delta^2/2=1), mean life mu. Bounds: mu*Gini (all mu), ln mu + h - 1 - gamma_E (large mu)."""
import numpy as np, pandas as pd
from scipy import stats, integrate
from scipy.special import digamma
from joblib import Parallel, delayed
class Hyper:
    w=np.array([.8,.2]); m=np.array([.5,3.])
    def pdf(s,x): return sum(w/m*np.exp(-np.asarray(x)/m) for w,m in zip(s.w,s.m))
    def sf(s,x): return sum(w*np.exp(-np.asarray(x)/m) for w,m in zip(s.w,s.m))
    def rvs(s,size,random_state): return random_state.exponential(1,size)*s.m[(random_state.random(size)<.2).astype(int)]
    def ppf(s,q): return 25.
from scipy.special import gamma as Ga
D={"Exponential":stats.expon(),"Erlang, 2 stages":stats.gamma(2,scale=.5),"Erlang, 4 stages":stats.gamma(4,scale=.25),"Weibull, rising hazard":stats.weibull_min(2,scale=1/Ga(1.5)),"Lognormal":stats.lognorm(.8,scale=np.exp(-.32)),"Hyperexponential, falling hazard":Hyper()}
def const(d):
    g=integrate.quad(lambda x:d.sf(x)*(1-d.sf(x)),0,60,limit=400)[0]; h=integrate.quad(lambda x:-d.pdf(x)*np.log(d.pdf(x)) if d.pdf(x)>1e-300 else 0,0,60,limit=400)[0]; return g,h
def one(k,mu,s,n=100):
    d=D[k]; g=np.random.default_rng([s,int(1000*mu),list(D).index(k)]); tau=mu*d.rvs(size=n,random_state=g); dt=min(.02,mu/50) if mu<=20 else .05
    N=int((mu*min(float(d.ppf(1-1e-7)),25)+25)/dt); t=np.arange(N+1)*dt; f=d.pdf(t/mu)/mu; f[0]=min(f[0],1e6); w=np.full(N+1,dt); w[[0,-1]]=dt/2; lw=np.log(f*w+1e-300); out=[]
    for x in tau:
        k0=max(1,int(round(x/dt))); inc=(2*dt)**.5*g.standard_normal(N)+np.where(np.arange(N)<k0,dt,-dt); l=np.r_[0,np.cumsum(inc)]; k0=min(k0,N); z=l+lw; m=z.max(); out.append(l[k0]-m-np.log(np.exp(z-m).sum()))
    return np.mean(out)
if __name__=="__main__":
    rows=[]; mus=[.25,.5,1,1.87,4,10,30,100]
    with Parallel(8) as P:
        for k in D:
            g,h=const(D[k])
            for mu in mus:
                e=np.array(P(delayed(one)(k,mu,s) for s in range(512))); rows.append([k,mu,e.mean(),e.std(ddof=1)/512**.5,mu*g,np.log(mu)+h-1-np.euler_gamma,g,h])
    o=pd.DataFrame(rows,columns="life rho price se gini_bound asym gini h".split()); o["C"]=np.log(o.rho)+digamma(1+1/o.rho); o["kept"]=1-o.price/o.rho; o["ratio"]=o.price/o.C; o.to_csv("../results/x_lifetimes.csv",index=False); print(o.round(3).to_string())
    assert (o.price<=o.gini_bound+3*o.se).all()
