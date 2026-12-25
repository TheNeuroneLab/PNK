import pandas as pd,sys
st=lambda a,b,c:"*" if b*c>0 else ""
for f in sys.argv[1:]:
    b=pd.read_csv(f"../results/r6_{f}.csv"); b["cov"]=b["cov"].astype(str); o=b[b["cov"].isin(["0.3","0.5","0.7","lwi"])&b.rule.isin(["sched_SD","SA","S","haircut","never_SD","raw_is","trail60"])]; print("\n",f,"filter SR",b[(b.rule=="SD")&b["cov"].isin(["0.3","0.5","0.7","lwi"])][["cov","sr"]].round(2).values.tolist())
    print(o.assign(x=[f"SR{a:+.2f}{st(a,b,c)} U{d:+.0f}{st(d,e,g)}" for a,b,c,d,e,g in zip(o.SD_dsr,o.SD_slo,o.SD_shi,o.SD_gap,o.SD_lo,o.SD_hi)]).pivot(index="rule",columns="cov",values="x").to_string())
