"""Price of unobserved death in the models that also contain a common calendar decline. The sizes in r7_models.price() refer to 1980; here they refer to the end of each factor's
original sample, and the share kept is simulated for Delta_t = Delta_0 exp(-g t) (check: g=0 must reproduce the closed form)."""
import sys; sys.argv=["r7_models.py","op","none"]
import numpy as np, pandas as pd
from engine import *; from panels import get; from theory import C_filter
Y,post,pubm,info=get("op"); th=info.th.values; n=info.n_is.values.astype(float); yf=Y.index.year.values+(Y.index.month.values-1)/12; first=yf[post.argmax(0)]
P=pd.read_pickle("../results/r7_fit_op.pkl")
def kept(D0,lam,g,paths=40000,dt=.02,seed=1):
    r=np.random.default_rng(seed); T=int(min(12/(lam+2*g),400)/dt); tau=r.exponential(1/lam,paths); p=np.ones(paths); L=V=0.
    lo=np.full(paths,30.)   # log odds
    for i in range(T):
        t=i*dt; D=D0*np.exp(-g*t); X=(tau>t); L+=.5*D*D*np.mean((X-p)**2)*dt; V+=.5*D*D*np.mean(X)*dt
        dR=D*X*dt+np.sqrt(dt)*r.standard_normal(paths); a=p*np.exp(D*dR-.5*D*D*dt); p=a/(a+1-p); p=p*np.exp(-lam*dt)
    return 1-L/V,V,L
for rho in (1.87,9.): k=kept(np.sqrt(2*.05*rho),.05,0.); print("check rho",rho,"sim",round(k[0],3),"exact",round(1-C_filter(rho)/rho,3))
for s in ("FD","FDM","FDC","SDC","FDCM","SDCM"):
    p=unpack(s,P[s]); A,W=nodes(p,th,n); g=p.get("g",0.) or 0.; sc=np.exp(-g*np.maximum(first-1980,0)); d2=12*(p["dl"]*A)**2/p["s2"]; d2=(d2*W).sum(1) if W.size>1 else d2[:,0]; D=np.sqrt(d2)*sc
    m=np.median(D); k=kept(m,p["lam"],g); print(s,"lam %.3f g %.3f Sharpe lost at sample end %.2f rho %.2f value at risk %.2f kept %.3f price/gamma %.2f"%(p["lam"],g,m,m*m/2/p["lam"],k[1],k[0],k[2]))
