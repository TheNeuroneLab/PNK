"""V6: investor who holds all factors jointly, w = Sigma^-1 mu, Sigma from the trailing 120 months, shrunk. usage: r6_multi.py src pub
Returns in volatility units; utility w'y - (w'y)^2/2 a month, in per cent a year for gamma=1 (divide by gamma)."""
import numpy as np, pandas as pd, sys
from joblib import Parallel, delayed
from rtx_eval import boot
def corr(h,sh):
    z=h; ok=~np.isnan(z); x=np.where(ok,z,0.); n=ok.T.astype(float)@ok; S=x.T@x/np.maximum(n,1)          # second moments, pairwise
    d=np.sqrt(np.where(np.diag(S)>0,np.diag(S),1.)); C=S/np.outer(d,d); C[n<36]=np.nan; iu=~np.eye(len(C),dtype=bool); C=np.where(np.isnan(C),np.nanmean(C[iu]),C); np.fill_diagonal(C,1.)
    if sh=="lw":    # Ledoit-Wolf intensity towards equicorrelation
        x=x/d; T=len(x); r=C[iu].mean(); G=np.full(C.shape,r); np.fill_diagonal(G,1.); pi=((x**2).T@(x**2)/T-(x.T@x/T)**2).sum(); g=((C-G)**2).sum(); a=np.clip(pi/g/T,.05,1.)
    elif sh=="eq": r=C[iu].mean(); G=np.full(C.shape,r); np.fill_diagonal(G,1.); a=1.
    elif sh=="lwi": # Ledoit-Wolf (2004) intensity towards the diagonal
        x=x/d; T=len(x); G=np.eye(len(C)); pi=((x**2).T@(x**2)/T-(x.T@x/T)**2).sum(); g=((C-G)**2).sum(); a=np.clip(pi/g/T,.01,1.)
    else: G=np.eye(len(C)); a=float(sh)
    V=(1-a)*C+a*G; V=V*np.outer(d,d); w,Q=np.linalg.eigh(V); return (Q*np.maximum(w,1e-2*w.max()/10))@Q.T
WIN=int(__import__("os").environ.get("WIN","120"))
def month(t,R,ks,sh,off):
    yy=R["yy"][t]; y,_=R["hist"]; u=~np.isnan(yy); V=corr(y[max(off+t-WIN,0):off+t][:,u],sh); M=np.array([R["F"][k][t,u] for k in ks]); W=np.linalg.solve(V,M.T).T; return W@yy[u],np.abs(W).sum(1)
def run(src,pb,ks=None,shs=("lwi","lw","0.1","0.2","0.3","0.5","0.7","0.9","1.0")):
    R=pd.read_pickle(f"../results/rtx_{src.replace(':','_')}_{pb}.pkl"); ks=ks or [k for k in R["F"] if not k.startswith("P_")]; T=len(R["yy"]); off=len(R["hist"][0])-T; o=[]; I=boot(T)
    for sh in shs:
        res=Parallel(4)(delayed(month)(t,R,ks,sh,off) for t in range(T)); P=np.array([r[0] for r in res]); L=np.array([r[1] for r in res]).mean(0); U=1200*(P-.5*P**2); SR=lambda p:p.mean(-1)/p.std(-1)*12**.5
        for i,k in enumerate(ks):
            r=dict(cov=sh,rule=k,util=U[:,i].mean(),sr=SR(P[:,i]),lev=L[i])
            # exposure chosen with hindsight-free scale 1; also utility at the scale that is optimal for the rule
            r["util_best_scale"]=1200*P[:,i].mean()**2/(2*(P[:,i]**2).mean())
            for z in ("SD","sched_SD"):
                j=ks.index(z); d=(U[:,j]-U[:,i])[I].mean(1); r[z+"_gap"]=(U[:,j]-U[:,i]).mean(); r[z+"_lo"],r[z+"_hi"]=np.percentile(d,[2.5,97.5]); ds=SR(P[:,j][I])-SR(P[:,i][I]); r[z+"_dsr"]=SR(P[:,j])-SR(P[:,i]); r[z+"_slo"],r[z+"_shi"]=np.percentile(ds,[2.5,97.5])
            o.append(r)
    o=pd.DataFrame(o); o.to_csv(f"../results/r6_{src.replace(":","_")}_{pb}{"" if WIN==120 else "_w"+str(WIN)}.csv",index=False); return o
if __name__=="__main__":
    o=run(sys.argv[1],int(sys.argv[2])); print(sys.argv[1:]); K=["SD","FD","sched_SD","SA","FA","S","haircut","never_SD","raw_is","trail60","SDM","SM"]
    print("Sharpe\n",o.pivot(index="rule",columns="cov",values="sr").loc[K].round(2).to_string()); print("filter minus rule: Sharpe [interval]\n",o.assign(x=[f"{a:.2f} [{b:.2f},{c:.2f}]" for a,b,c in zip(o.SD_dsr,o.SD_slo,o.SD_shi)]).pivot(index="rule",columns="cov",values="x").loc[K].to_string()); print("utility gain of filter\n",o.assign(x=[f"{a:.0f} [{b:.0f},{c:.0f}]" for a,b,c in zip(o.SD_gap,o.SD_lo,o.SD_hi)]).pivot(index="rule",columns="cov",values="x").loc[K].to_string())
