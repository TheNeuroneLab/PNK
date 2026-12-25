"""V4/V7/V10: model fits, price quantities and simulated tests on any panel. usage: r7_models.py src fit SPEC,SPEC.. B | test H0 H1 B"""
import sys, json, numpy as np, pandas as pd
from joblib import Parallel, delayed
from engine import *; from panels import get
from theory import C_filter
src=sys.argv[1]; Y,post,pubm,info=get(src); y=Y.values; r=post.any(1); y,post=y[r],post[r]; th=info.th.values; n=info.n_is.values.astype(float); yf=(Y.index.year.values+(Y.index.month.values-1)/12)[r]; ok=post&~np.isnan(y); T,N=y.shape; L=24; tag=src.replace(":","_")
def wfit(sp,yv,starts,w=None):
    lag=lagx(yv) if "M" in sp else None; w=np.ones(T) if w is None else w; m=ok.sum(); best=None
    for s in starts:
        q=minimize(lambda x:-(w@cforward(sp,unpack(sp,x),yv,post,th,n,yf,False,lag)[0])/m+1e-8*np.sum(np.square(x)),s,method="L-BFGS-B",bounds=[(-9,6)]*len(s),options=dict(ftol=1e-10,maxiter=300))
        if best is None or q.fun<best.fun: best=q
    return best.x,-best.fun*m
def starts(sp):
    s=start(sp); o=[s]
    if "T" in sp: k=1 if "F" in sp else 2; a=list(s); a[k]=-1.; a[k+1]=2.; o.append(a)
    if "T" in sp and "C" in sp: a=list(s); a[0]=.6 if "F" in sp else .1; o.append(a)
    if "D" in sp: k=1 if "F" in sp else 2; a=list(s); a[k]=-2.; a[k+1]=-3.4; a[k+2]=2.; o.append(a)
    return o
def price(sp,p):   # median detectability ratio, share kept, price at gamma=1. Random size: averages over the posterior of the size given the in-sample estimate
    A,W=nodes(p,th,n); d2=12*(p["dl"]*A)**2/p["s2"]; rho=np.maximum((d2*W).sum(1)/(2*p["lam"]),1e-9) if W.size>1 else np.maximum(d2[:,0]/(2*p["lam"]),1e-9)
    m=np.median(rho); return m,1-C_filter(max(m,.02))/max(m,.02),C_filter(max(m,.02)),float((rho<3).mean())
def simulate(sp,p,g,E):
    I=((g.integers(0,T,T//L+1)[:,None]+np.arange(L))%T).ravel()[:T]; e=E[I].copy()
    for j in range(N): m=np.isnan(e[:,j]); e[m,j]=g.choice(E[~np.isnan(E[:,j]),j],m.sum())
    if "b" in p: a=p["b"]*th
    else: w=p["om"]**2/(p["om"]**2+1/n); a=w*th+(1-w)*p["m"]+np.sqrt(w/n)*g.standard_normal(N)
    age=(np.cumsum(post,0)-1)/12.; sc=ex(-p["g"]*age) if "A" in sp else ex(-p["g"]*np.maximum(yf-1980,0))[:,None] if "C" in sp else 1.
    life=np.where(g.random(N)<p["pi0"],0,g.exponential(12/p["lam"],N) if p["lam"]>0 else 1e9); X=(np.cumsum(post,0)-1)<life; mu=a*sc*np.where(X,1,1-p["dl"])
    if "M" not in sp: return np.where(ok,mu+e,np.nan)
    z=np.zeros((T+12,N)); Yz=np.nan_to_num(y); pre=~post   # returns before the original sample ends are kept as observed
    for t in range(T): z[t+12]=np.where(pre[t],Yz[t],mu[t]+e[t]+p["ph1"]*z[t+11]+p["ph2"]*z[t:t+11].mean(0)) 
    return np.where(ok|pre&~np.isnan(y),z[12:],np.nan)
def sup(a,b,x):   # start for model b from estimates of nested or related model a
    pa=unpack(a,x); return None
if __name__=="__main__":
    if sys.argv[2]=="fit":
        SP=sys.argv[3].split(","); B=int(sys.argv[4]); J=[(s,k) for s in SP for k in starts(s)]; R={}
        for (s,k),q in zip(J,Parallel(-1)(delayed(wfit)(s,y,[k]) for s,k in J)):
            if s not in R or q[1]>R[s][1]: R[s]=q
        ref=SP[0]; per={s:cforward(s,unpack(s,R[s][0]),y,post,th,n,yf)[0] for s in SP}; g=np.random.default_rng(3).integers(0,T,(4000,T//L+1)); I=((g[:,:,None]+np.arange(L))%T).reshape(4000,-1)[:,:T]; rows=[]
        for s in SP:
            p=unpack(s,R[s][0]); d=per[ref]-per[s]; lo,hi=np.percentile(d[I].sum(1),[2.5,97.5]); z=dict(src=src,N=N,spec=s,k=len(R[s][0]),ll=per[s].sum(),gap=d.sum(),lo=lo,hi=hi,**{k:v for k,v in p.items()})
            if "D" in s: z.update(zip(("rho","kept","C","below3"),price(s,p)))
            rows.append(z)
        o=pd.DataFrame(rows)
        if B:
            wt=lambda s:(lambda w:w/w.mean())(np.repeat(np.random.default_rng([s,11]).exponential(size=T//24+1),24)[:T]); BS=Parallel(-1)(delayed(wfit)(ref,y,[list(R[ref][0])],wt(s)) for s in range(B)); Q=[(lambda p:[p["pi0"],p["lam"],p["dl"],*price(ref,p)[:3]])(unpack(ref,b[0])) for b in BS]
            for k,c in zip(("pi0","lam","dl","rho","kept","C"),np.percentile(np.array(Q),[2.5,97.5],axis=0).T): o.loc[0,k+"_lo"],o.loc[0,k+"_hi"]=c
        o.to_csv(f"../results/r7_fit_{tag}.csv",index=False); pd.to_pickle({s:R[s][0] for s in SP},f"../results/r7_fit_{tag}.pkl"); c=[k for k in o if k not in("src","N","eta")]; print(src,"N",N); print(o[c].round(3).to_string(index=False))
    else:
        a,b,B=sys.argv[3],sys.argv[4],int(sys.argv[5]); P=pd.read_pickle(f"../results/r7_fit_{tag}.pkl"); la,lb=(cforward(s,unpack(s,P[s]),y,post,th,n,yf)[0].sum() for s in (a,b)); obs=2*(lb-la); p=unpack(a,P[a]); _,F,_=cforward(a,p,y,post,th,n,yf,True); X=0.
        if "M" in a: l1,l2=lagx(y); X=p["ph1"]*l1+p["ph2"]*l2
        E=np.where(ok,y-X,np.nan); E=E-np.nanmean(E,0)
        def null(s): yv=simulate(a,p,np.random.default_rng([s,31]),E); u=wfit(a,yv,[list(P[a])]); v=wfit(b,yv,[list(P[b])]+([[*u[0][:len(u[0])-0]]] if len(P[a])==len(P[b]) and 0 else [])); return 2*(v[1]-u[1])
        nl=np.array(Parallel(-1)(delayed(null)(s) for s in range(B))); o=dict(src=src,h0=a,h1=b,obs=obs,B=B,p=(1+(nl>=obs).sum())/(1+B),med=float(np.median(nl)),q95=float(np.percentile(nl,95)),q99=float(np.percentile(nl,99))); print(o); json.dump({k:(v if isinstance(v,(str,int)) else float(v)) for k,v in o.items()},open(f"../results/r7_test_{tag}_{a}_{b}.json","w"))
