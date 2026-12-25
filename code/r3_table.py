"""Collect the race over all panels: utility, gap of schedule and learner over benchmarks. Files present only."""
import pandas as pd,numpy as np,os,sys
from rtx_eval import table
K=["SD","sched_SD","SA","FA","S","haircut","raw_is","never_SD","trail60","FD","sched_FD","SM","FM","SDM","FDM","sched_SDM","sched_FDM"]
f3=lambda a,b,c:f"{a:.1f} [{b:.1f},{c:.1f}]"+("*" if b*c>0 else "")
for s in (sys.argv[1:] or ["op_1","op_0","opsub_1","net_1","net0.5_1","nyse20_1","nyse_1","p5_1","vw_1","jkp_world_ex_us_1","jkp_world_ex_us_0"]):
    f=f"../results/rtx_{s}.pkl"
    if not os.path.exists(f): continue
    R=pd.read_pickle(f); t=table(R,("SD","sched_SD","SA","sched_SDM","SDM")).set_index("rule").loc[K]; t.to_csv(f"../results/r3_{s}.csv"); i=R["info"]; o=pd.DataFrame({"util":t.util.round(1),"s":t.s.round(2),**{z:[f3(*r) for r in t[[z+"_gap",z+"_lo",z+"_hi"]].values] for z in ("SD","sched_SD","SA","sched_SDM","SDM")}}); print("\n",s,"N",len(i),"from",R["years"][0],"obs",(~np.isnan(R["yy"])).sum()); print(o.to_string())
