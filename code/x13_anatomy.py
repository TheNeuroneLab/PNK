"""Exact split of realised utility: U = q (s - 1/2), q = size of the bets, s = weighted slope of realised on predicted returns. Also: concentration of filter minus schedule in single months."""
import numpy as np, pandas as pd
rows=[]; con=[]
for t in ("op","jkp_world_ex_us"):
    R=pd.read_pickle(f"../results/e2b_t_{t}_36.pkl"); F,yy,s2=R["F"],R["yy"],R["s2"]; n=(~np.isnan(yy)).sum(); T=pd.read_csv(f"../results/e2b_rules_t_{t}_36.csv").set_index("rule")
    for k in F:
        if k=="p": continue
        f=np.where(np.isnan(yy),np.nan,F[k]); q=12e3*np.nansum(f*f/s2)/n; s=np.nansum(f*yy/s2)/np.nansum(f*f/s2); assert abs(q*(s-.5)-T.util[k])<.05; rows.append([t,k,q,s,q*(s-.5)])
    d=pd.Series(R["U"]["filter_partial"]-R["U"]["schedule_partial"],index=R["idx"]); g=d.sort_values(); con.append([t,d.sum()/n,(d.sum()-g.iloc[:12].sum())/n,(d.sum()-g.iloc[-12:].sum())/n,int(sum((x>=pd.Period("2008-01"))&(x<=pd.Period("2009-12")) for x in g.index[:12]))])
pd.DataFrame(rows,columns="panel rule size slope util".split()).to_csv("../results/x13_anatomy.csv",index=False); c=pd.DataFrame(con,columns="panel gap without_worst12 without_best12 worst_in_2008_09".split()); c.to_csv("../results/x13_concentration.csv",index=False); print(c.round(2).to_string())
