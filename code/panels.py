"""All panels used in the referee experiments. get(src) -> Y (T x N, standardised), post (after original sample), pub (after publication year), info (th, n_is)."""
import numpy as np, pandas as pd, re
import data
RAW="../data/raw/"; ALT={"nyse20":"LiqScreen_ME_gt_NYSE20pct","nyse":"LiqScreen_NYSEonly","p5":"LiqScreen_Price_gt_5","vwdec":"DecilesVW"}
def raw(src):
    if src in ALT:
        d=pd.read_parquet(RAW+f"alt/{ALT[src]}.parquet"); d=d[d.port=="LS"]; d["m"]=pd.to_datetime(d.date).dt.to_period("M"); return d.pivot_table(index="m",columns="signalname",values="ret")
    r,_,_=data.load("vw" if src=="vw" else "op",36); return r
def costs(idx):   # per cent a month, charged in the month after the trade, spread evenly over the holding period
    c=pd.read_parquet("../results/r4_costs.parquet").replace([np.inf,-np.inf],np.nan); c["m"]=pd.PeriodIndex.from_ordinals(c.m.values-1970*12,freq="M"); c["cm"]=c.cost/c.per
    w=c.pivot_table(index="m",columns="signal",values="cm").reindex(idx); return w.ffill(limit=12).shift(1)
def get(src,win=36,min_is=60,min_post=24):
    if src.startswith("jkp:"):
        from jkp import panel_jkp
        Y,post,info=panel_jkp(src[4:],win); d=pd.read_excel(RAW+"jkp/fd.xlsx"); d=d[d.abr_jkp.notna()].drop_duplicates("abr_jkp").set_index("abr_jkp").cite.fillna("").astype(str); py=[re.findall(r"\((\d{4})",d.get(c,"")) for c in Y]
        info["Year"]=[int(p[0]) if p else s+4 for p,s in zip(py,info.SampleEndYear)]; info["Year"]=np.maximum(info.Year,info.SampleEndYear); us=__import__("jkp").wide("usa"); info["n_is"]=[us[c][(us.index.year<=s)].notna().sum() for c,s in zip(Y,info.SampleEndYear)]
        info["n_is"]=info.n_is.clip(60,500); yr=Y.index.year.values; return Y,post,post&(yr[:,None]>info.Year.values[None,:]),info
    net=src.startswith("net"); base="op" if net or src=="opsub" else src; r=raw(base); doc=pd.read_csv(RAW+"SignalDoc.csv").set_index("Acronym"); r=r[[c for c in r if c in doc.index]]; r=r.reindex(pd.period_range(r.index.min(),r.index.max(),freq="M"))
    if net or src=="opsub":   # clean subset: equal weights, no price or exchange filter, so that rebuilt weights match the portfolios
        f=doc.Filter.fillna("").astype(str); ok=[c for c in r if doc["Stock Weight"][c]=="EW" and not re.search("prc|exchcd",f[c])]; k=costs(r.index); ok=[c for c in ok if c in k]; r=r[ok]
        if net: h=float(src[3:]) if src[3:] else 1.; r=r-h*k[ok]     # net0.5 = half the measured spread
    vol=(raw("op").reindex(r.index)[r.columns] if net else r).rolling(win,min_periods=24).std().shift(1); y=(r/vol).where(vol>0); yr=y.index.year.values; keep=[]; th=[]
    for c in y:
        s0,s1=doc.SampleStartYear[c],doc.SampleEndYear[c]; a=y[c].values[(yr>=s0)&(yr<=s1)]; a=a[~np.isnan(a)]
        if len(a)>=min_is and (~np.isnan(y[c].values[yr>s1])).sum()>=min_post and a.mean()>0: keep.append(c); th.append((a.mean()/a.std(),len(a)))
    info=doc.loc[keep,["Year","SampleStartYear","SampleEndYear","Cat.Economic"]].copy(); info["th"]=[t[0] for t in th]; info["n_is"]=[t[1] for t in th]; info["Year"]=np.maximum(info.Year,info.SampleEndYear)
    post=yr[:,None]>info.SampleEndYear.values[None,:]; return y[keep],post,post&(yr[:,None]>info.Year.values[None,:]),info
if __name__=="__main__":
    for s in ["op","opsub","net","net0.5","nyse20","nyse","p5","vw","jkp:world_ex_us"]:
        Y,post,pub,i=get(s); print("%-16s N %d  post obs %d  published obs %d  median IS Sharpe %.2f"%(s,len(i),(post&Y.notna().values).sum(),(pub&Y.notna().values).sum(),i.th.median()*12**.5))
