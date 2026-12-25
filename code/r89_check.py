"""Monte Carlo checks of the CUSUM cost and the revival price for the online appendix."""
import pandas as pd,numpy as np
from joblib import Parallel,delayed
from r8_cusum import mc,total; import r9_revival as r9
A=[(1.87,1.2),(1.87,3.),(5,2.),(10,3.)]; Bv=[(1.,.053,.02),(1.,.053,.18),(.5,.05,.05),(2.,.2,.1)]
a=Parallel(4)(delayed(mc)(h,r,20000,.0005,3) for r,h in A); b=Parallel(4)(delayed(r9.mc)(*p,s) for p in Bv for s in range(24)); b=np.array(b).reshape(4,24)
o=[("cusum",f"CUSUM, $h={h:g}$, $\\rho={r:g}$",total(h,r),*m) for (r,h),m in zip(A,a)]+[("revival",f"Revival, $\\Delta={p[0]:g}$, $\\lambda={p[1]:g}$, $\\eta={p[2]:g}$",r9.price(*p),m.mean(),m.std(ddof=1)/24**.5) for p,m in zip(Bv,b)]
o=pd.DataFrame(o,columns="kind case exact sim se".split()); o["z"]=(o.sim-o.exact)/o.se; o.to_csv("../results/r89_mc.csv",index=False); print(o.to_string())
