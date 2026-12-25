"""Utility table with block-bootstrap intervals for a stored rtx run. usage: rtx_eval.py src pub [bp]"""
import numpy as np, pandas as pd, sys
def boot(T,B=4000,L=24): g=np.random.default_rng(1).integers(0,T,(B,T//L+1)); return ((g[:,:,None]+np.arange(L))%T).reshape(B,-1)[:,:T]
def table(R,refs=("SD","sched_SD")):
    F,yy,s2=R["F"],R["yy"],R["s2"]; n=(~np.isnan(yy)).sum(1); BI=boot(len(yy)); U={k:12e3*np.nansum((F[k]*yy-.5*F[k]**2)/s2,axis=1) for k in F if not k.startswith("P_")}; rows=[]
    for k in U:
        q=12e3*np.nansum(np.where(np.isnan(yy),np.nan,F[k]**2/s2)); r=[k,U[k].sum()/n.sum(),12e3*np.nansum(F[k]*yy/s2)/q]
        for z in refs: d=U[z]-U[k]; b=d[BI].sum(1)/n[BI].sum(1); r+=[d.sum()/n.sum(),*np.percentile(b,[2.5,97.5])]
        rows.append(r)
    return pd.DataFrame(rows,columns=["rule","util","s"]+[f"{z}_{c}" for z in refs for c in ("gap","lo","hi")]).sort_values("util",ascending=False)
if __name__=="__main__":
    R=pd.read_pickle(f"../results/rtx_{sys.argv[1].replace(':','_')}_{sys.argv[2]}.pkl"); refs=sys.argv[3].split(",") if len(sys.argv)>3 else ("SD","sched_SD"); t=table(R,refs); print(sys.argv[1:],R["years"][0],"obs",(~np.isnan(R["yy"])).sum()); print(t.round(2).to_string(index=False)); t.to_csv(f"../results/rtx_{sys.argv[1].replace(':','_')}_{sys.argv[2]}.csv",index=False)
