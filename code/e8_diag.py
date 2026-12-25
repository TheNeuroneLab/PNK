import pandas as pd, numpy as np
from scipy.special import digamma
R=pd.read_pickle("../results/e2b_t_op_36.pkl"); U,n,idx=R["U"],R["n"],R["idx"]; yr=idx.year
d=pd.Series(U["filter_partial"]-U["schedule_partial"],index=yr); N=pd.Series(n,index=yr)
for a,b in [(1996,2000),(2001,2005),(2006,2010),(2011,2015),(2016,2020),(2021,2025)]: m=(yr>=a)&(yr<=b); print(a,b,"filter-schedule %.1f"%(d.values[m].sum()/n[m].sum()),"filter-never %.1f"%((U["filter_partial"]-U["never_leave"])[m].sum()/n[m].sum()))
w=pd.Series(d.values/n,index=idx.astype(str)).sort_values(); print("worst months",w.head(8).round(1).to_dict()); print("best",w.tail(5).round(1).to_dict())
