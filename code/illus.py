"""Data for two illustrative figures. Path: rho=2.5 (Delta .5, lambda .05), death fixed at year 20 (the mean life), seed 1 (first seed, not searched)."""
import numpy as np, pandas as pd, json
g=np.random.default_rng(1); D,lam=.5,.05; N=40*12; d=D/12**.5; X=(np.arange(N)<240)*1.; y=d*X+g.standard_normal(N); p=np.empty(N+1); p[0]=1
for t in range(N): l=np.exp(d*y[t]-d*d/2); p[t+1]=p[t]*l/(p[t]*l+1-p[t])*np.exp(-lam/12)
loss=np.r_[0,np.cumsum(.5*d*d*(X-p[:-1])**2)]; cum=np.r_[0,np.cumsum(y)]/12**.5; T=np.arange(N+1)/12
R=pd.read_pickle("../results/e2b_t_op_36.pkl"); P=pd.DataFrame(R["F"]["p"],index=R["idx"].year+(R["idx"].month-1)/12,columns=R["info"].index)
fac={"Mom12m":"Momentum","Size":"Size","BMdec":"Book-to-market","LRreversal":"Long-run reversal"}
out=dict(path=dict(t=T[::6].tolist(),p=p[::6].tolist(),loss=loss[::6].tolist(),cum=cum[::6].tolist(),before=loss[240],total=loss[-1]),fac={k:dict(t=P.index[::6].tolist(),p=P[k].values[::6].tolist()) for k in fac})
json.dump(out,open("../results/illus.json","w"))
print("path: loss before death %.3f, total by yr 40 %.3f, C(2.5)=.855; p at death %.2f; p<.5 first after death yr %.1f; p<.05 yr %.1f"%(loss[240],loss[-1],p[240],T[240+np.argmax(p[240:]<.5)],T[240+np.argmax(p[240:]<.05)]))
print("p range before death",p[:240].min().round(2))
for k in fac:
    s=P[k].dropna(); b=s[s<.05]; print(k,"start %.2f"%s.iloc[0],"min %.3f max %.2f"%(s.min(),s.max()),"first<.05:",round(b.index[0],1) if len(b) else None,"last>.05:",round(s[s>.05].index[-1],1),"last %.3f"%s.iloc[-1],{y:round(s[s.index>=y].iloc[0],2) for y in (1996,2000,2005,2010,2015,2020,2025)})
# decomposition of the expected price: before vs after death, by simulation (rho grid)
def dec(rho,n=20000,dt=.01):
    g=np.random.default_rng(int(rho*100)); D=2**.5; tau=g.exponential(rho,n); p=np.ones(n); a=b=0; q=np.exp(-dt/rho)
    for k in range(int((8*rho+12)/dt)):
        X=(k*dt<tau)*1.; e=(X-p)**2*dt; a+=(e*X).mean(); b+=(e*(1-X)).mean(); l=np.exp(D*(D*X*dt+dt**.5*g.standard_normal(n))-dt); p=p*l/(p*l+1-p)*q
    return a,b
for r in (.5,1.87,5,20): a,b=dec(r); print("rho",r,"before death %.3f after %.3f share before %.2f"%(a,b,a/(a+b)))
