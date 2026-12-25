"""Panel of standardised long-short returns: y = r_t / vol_{t-1} (lagged, real time). Months x factors."""
import numpy as np, pandas as pd, functools
RAW="../data/raw/"
@functools.lru_cache
def load(src="op", win=36, cat="Predictor"):
    d=pd.read_parquet(RAW+{"op":"op","vw":"vwforce","placebo":"placebo"}[src]+".parquet",columns=["signalname","port","date","ret"])
    d=d[d.port=="LS"]; d["m"]=pd.to_datetime(d.date).dt.to_period("M")
    r=d.pivot_table(index="m",columns="signalname",values="ret"); r=r.reindex(pd.period_range(r.index.min(),r.index.max(),freq="M"))
    doc=pd.read_csv(RAW+"SignalDoc.csv").set_index("Acronym")
    doc=doc.loc[[c for c in r.columns if c in doc.index]]
    r=r[doc.index]
    vol=r.rolling(win,min_periods=24).std().shift(1)
    y=(r/vol).where(vol>0)
    return r,y,doc
def panel(src="op",win=36,min_is=60,min_post=24):
    """returns y (T x N), post mask, in-sample monthly Sharpe th, info frame"""
    if src.startswith("jkp:"):
        from jkp import panel_jkp
        Y,post,info=panel_jkp(src[4:],win); info["Year"]=info.SampleEndYear+4  # publication year unknown: step model not reported
        return Y,post,info
    r,y,doc=load(src,win); yr=y.index.year.values
    keep=[];th=[]
    for c in y.columns:
        s0,s1=doc.SampleStartYear[c],doc.SampleEndYear[c]
        a=y[c].values[(yr>=s0)&(yr<=s1)]; a=a[~np.isnan(a)]
        b=np.sum(~np.isnan(y[c].values[yr>s1]))
        if len(a)>=min_is and b>=min_post and a.mean()>0: keep.append(c); th.append((a.mean()/a.std(),len(a)))
    info=doc.loc[keep,["Year","SampleStartYear","SampleEndYear","Cat.Economic"]].copy()
    info["th"]=[t[0] for t in th]; info["n_is"]=[t[1] for t in th]
    Y=y[keep]; post=(yr[:,None]>info.SampleEndYear.values[None,:])
    return Y,post,info
