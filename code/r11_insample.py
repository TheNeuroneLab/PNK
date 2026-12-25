"""V11: why the unadjusted in-sample Sharpe rule does well abroad. Identity U=q(s-1/2); s=slope of realised premium on in-sample Sharpe. Break-even mortality."""
import numpy as np, pandas as pd
from rtx_eval import boot
for f in ("op","jkp_world_ex_us"):
    R=pd.read_pickle(f"../results/e2b_t_{f}_36.pkl"); F,yy,s2=R["F"],R["yy"],R["s2"]; n=(~np.isnan(yy)).sum(1); BI=boot(len(yy)); yr=R["idx"].year.values; U={k:12e3*np.nansum((F[k]*yy-.5*F[k]**2)/s2,1) for k in ("filter_partial","schedule_partial","raw_is","const_haircut","never_leave")}
    def gap(a,b,m=slice(None)): d=(U[a]-U[b]); return d
    q=12e3*np.nansum(np.where(np.isnan(yy),np.nan,F["raw_is"]**2/s2),1); a=12e3*np.nansum(F["raw_is"]*yy/s2,1); print(f,"s raw %.3f [%.3f,%.3f]"%(a.sum()/q.sum(),*np.percentile(a[BI].sum(1)/q[BI].sum(1),[2.5,97.5])),"q",round(q.sum()/n.sum(),1))
    for k in ("raw_is","schedule_partial","const_haircut"): d=gap("filter_partial",k); print("  filter -",k,"%.1f [%.1f,%.1f]"%(d.sum()/n.sum(),*np.percentile(d[BI].sum(1)/n[BI].sum(1),[2.5,97.5])))
    e=[yr.min()]+[y for y in (2001,2008,2013,2019) if y>yr.min()]+[yr.max()+1]
    for l,h in zip(e[:-1],e[1:]):
        m=(yr>=l)&(yr<h); s=a[m].sum()/q[m].sum(); P=F["p"][m]; print("  %d-%d s=%.2f"%(l,h-1,s),{k:round(U[k][m].sum()/n[m].sum(),1) for k in U},"mean p %.2f"%np.nanmean(np.where(np.isnan(yy[m]),np.nan,P)))
    age=np.array([(R["idx"].year.values-s)/1. for s in R["info"].SampleEndYear]).T; W=F["raw_is"]**2/s2; ok=~np.isnan(yy)
    print("  s by age",{f"{l}-{h}":round(float((F['raw_is']*yy/s2)[ok&(age>l)&(age<=h)].sum()/W[ok&(age>l)&(age<=h)].sum()),2) for l,h in ((0,5),(5,10),(10,15),(15,20),(20,60))})
