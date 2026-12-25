import pandas as pd, numpy as np, glob, re
D="../data/raw/jkp/"
def wide(z):
    x=pd.read_csv(glob.glob(D+f"x_{z}/*.csv")[0]); x["m"]=pd.to_datetime(x.date).dt.to_period("M"); r=x.pivot_table(index="m",columns="name",values="ret"); return r.reindex(pd.period_range(r.index.min(),r.index.max(),freq="M"))
def details():
    d=pd.read_excel(D+"fd.xlsx"); d=d[d.abr_jkp.notna()]; s=d["in-sample period"].astype(str).str.extract(r"(\d{4})\D+(\d{4})").astype(float); d["s0"],d["s1"]=s[0],s[1]
    return d.dropna(subset=["s0","s1"]).drop_duplicates("abr_jkp").set_index("abr_jkp")[["s0","s1"]]
def panel_jkp(region,win=36,min_is=60,min_post=24):
    us,r,d=wide("usa"),wide(region),details(); vol=lambda x:x.rolling(win,min_periods=24).std().shift(1); yu=us/vol(us); y=r/vol(r); keep=[];rows=[]
    for c in [c for c in y if c in d.index and c in us]:
        a=yu[c][(yu.index.year>=d.s0[c])&(yu.index.year<=d.s1[c])].dropna(); post=y[c][y.index.year>d.s1[c]].notna().sum()
        if len(a)>=min_is and a.mean()>0 and post>=min_post: keep.append(c); rows.append((a.mean()/a.std(),d.s1[c]))
    info=pd.DataFrame(rows,index=keep,columns=["th","SampleEndYear"]); Y=y[keep]; return Y,Y.index.year.values[:,None]>info.SampleEndYear.values[None,:],info
if __name__=="__main__":   # US in-sample only: sign convention and coverage. Holdout returns not summarised.
    us,d=wide("usa"),details(); m=[us[c][(us.index.year>=d.s0[c])&(us.index.year<=d.s1[c])].mean() for c in us if c in d.index]; print("matched",len(m),"share positive in US in-sample",np.mean(np.array(m)>0)); print(d.s1.describe().round(0).to_dict())
