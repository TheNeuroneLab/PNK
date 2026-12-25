"""Referee V4: factor-level trading costs. Target weights of each long-short portfolio are rebuilt from firm-level signals (release 2026.10); a trade costs half the
Corwin-Schultz spread of the stock traded (the release's BidAskSpread signal). Equal weights. Output: monthly cost (per cent of one leg), turnover, spread paid."""
import numpy as np, pandas as pd, pyarrow.parquet as pq
from joblib import Parallel, delayed
F="../data/raw/signals_wide.parquet"; doc=pd.read_csv("../data/raw/SignalDoc.csv").set_index("Acronym"); names=set(pq.ParquetFile(F).schema.names)
b=pq.read_table(F,columns=["permno","yyyymm","BidAskSpread"]).to_pandas(); b=b[b.BidAskSpread.notna()]; print(b.BidAskSpread.describe(percentiles=[.01,.25,.5,.75,.99]).round(4).to_dict())
print("mean spread by decade",b.groupby(b.yyyymm//1000).BidAskSpread.agg(["mean","median"]).round(4).T.to_string())
b["m"]=(b.yyyymm//100)*12+b.yyyymm%100-1; med=b.groupby("m").BidAskSpread.median(); b=b.set_index(["permno","m"]).BidAskSpread.astype("float32"); b.to_pickle("/tmp/r4_spread.pkl")
def one(c):
    d=doc.loc[c]; x=pq.read_table(F,columns=["permno","yyyymm",c]).to_pandas().dropna(); x["m"]=(x.yyyymm//100)*12+x.yyyymm%100-1; s=x[c].astype(float)
    per=int(d["Portfolio Period"]) if d["Portfolio Period"]==d["Portfolio Period"] else 1; st=int(d["Start Month"]) if d["Start Month"]==d["Start Month"] else 6
    x=x[((x.m%12+1)-st)%per==0]; q=d["LS Quantile"] if d["LS Quantile"]==d["LS Quantile"] else .1
    if d["Cat.Form"]=="discrete":
        g=x.groupby("m")[c]; hi,lo=g.transform("max"),g.transform("min"); L=x[c]==hi; S=(x[c]==lo)&(hi>lo)
    else:
        g=x.groupby("m")[c]; L=x[c]>=g.transform(lambda v:v.quantile(1-q)); S=x[c]<=g.transform(lambda v:v.quantile(q))
    w=pd.concat([x[L][["permno","m"]].assign(leg=1.),x[S][["permno","m"]].assign(leg=-1.)]); w["w"]=w.leg/w.groupby(["m","leg"]).permno.transform("size"); w=w.groupby(["m","permno"]).w.sum()
    sp=pd.read_pickle("/tmp/r4_spread.pkl"); ms=sorted(w.index.get_level_values(0).unique()); out=[]; prev=None
    for t in ms:
        cur=w.loc[t]
        if prev is not None and t-tp==per:
            dw=cur.sub(prev,fill_value=0).abs(); dw=dw[dw>1e-12]; h=sp.reindex(pd.MultiIndex.from_arrays([dw.index,np.full(len(dw),t)])).values; h=np.where(np.isnan(h),med.get(t,np.nan),h); out.append((t,dw.sum()/4,100*(dw.values*h/2).sum(),100*(dw.values*h).sum()/dw.sum() if len(dw) else np.nan))
        prev,tp=cur,t
    o=pd.DataFrame(out,columns=["m","turn","cost","spread"]); o["signal"]=c; o["per"]=per; return o   # turn: one-sided, average of the legs, per rebalancing; cost charged to the month after m
if __name__=="__main__":
    ps=[c for c in doc.index if c in names and doc["Cat.Signal"][c]=="Predictor"]; R=pd.concat(Parallel(3)(delayed(one)(c) for c in ps)); R.to_parquet("../results/r4_costs.parquet"); import os; os.remove("/tmp/r4_spread.pkl")
    a=R.groupby("signal").agg(turn=("turn","mean"),cost=("cost","mean"),spread=("spread","mean"),per=("per","first")); a["turn_m"]=a.turn/a.per; a["cost_m"]=a.cost/a.per; print(a.describe().round(3).to_string()); print(a.loc[["Mom12m","BM","AssetGrowth","Accruals","IdioVol3F","IndMom"]].round(3))
