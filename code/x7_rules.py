"""X7 more rules, X8 costs, X9 power. Uses the stored real-time run e2b (parameters and positions)."""
import numpy as np, pandas as pd, sys
from data import load, panel; from rt import *
src=sys.argv[1]; tag=src.replace(":","_"); R=pd.read_pickle(f"../results/e2b_t_{tag}_36.pkl"); F,yy,PAR,c,years,info,s2=[R[k] for k in "F yy PAR c years info s2".split()]
Y,post,_=panel(src,36); y=Y.values; th=info.th.values; yr=Y.index.year.values; ok=post&~np.isnan(y); ev=np.isin(yr,years); X=pd.DataFrame(np.where(ok,y,np.nan)); hc=np.array([c[q][0] for q in yr[ev]])[:,None]*th
def tr(k): m=X.rolling(k,min_periods=12).mean().shift(1).values[ev]; return np.where(np.isnan(m),hc,m)
F=dict(F); F["trail36"]=tr(36); F["trail120"]=tr(120); e=X.ewm(halflife=60,min_periods=12).mean().shift(1).values[ev]; F["ewma60"]=np.where(np.isnan(e),hc,e)
m60=tr(60); F["stop_neg60"]=np.where(m60<0,0,hc)
# normal learner: permanent premium, prior N(h*th, v*th^2) fitted each January by moments on factor means
S=np.where(ok,y,0).cumsum(0); K=ok.cumsum(0); out=[]
for q in years:
    tr_=np.where(yr<q)[0][-1]; nn,ss=K[tr_],S[tr_]; g=nn>=24; h,sg2=c[q]; mn=ss[g]/nn[g]; v=max(np.mean((mn-h*th[g])**2-sg2/nn[g])/np.mean(th[g]**2),1e-6)
    i=np.where(yr==q)[0]; k0,s0=K[i-1],S[i-1]; pr=v*th**2; out.append((h*th*sg2+pr*s0)/(sg2+pr*k0))
F["normal"]=np.vstack(out)
# CUSUM exit (h=ln20) on the alive premium with parameters of the year, statistic carried forward
st=np.zeros(len(th)); dead=np.zeros(len(th),bool); out=[]
for t in range(len(y)):
    q=yr[t]; par=PAR[max(q,years[0])]["partial"]; b,pi0,lam,dl,v2,nu=par; a=b*th; d=(1-dl)*a
    if q in PAR: out.append(np.where(dead,d,a))
    z=np.where(ok[t],((a-d)*(a+d)/2-(a-d)*np.where(ok[t],y[t],0))/v2,0); st=np.maximum(st+z,0); dead|=st>=np.log(20)
F["cusum"]=np.vstack(out)
T=len(yy); n=(~np.isnan(yy)).sum(1); rng=np.random.default_rng(1); L=24; B=4000; BI=((rng.integers(0,T,(B,T//L+1))[:,:,None]+np.arange(L))%T).reshape(B,-1)[:,:T]
U={k:12e3*np.nansum((F[k]*yy-.5*F[k]**2)/s2,axis=1) for k in F if k!="p"}; bn=n[BI].sum(1); rows=[]
if src=="op": r,_,_=load("op",36); r=r[info.index]; vol=(r.rolling(36,min_periods=24).std().shift(1)/100).values[ev]
else: import jkp; r=jkp.wide(src[4:])[info.index]; vol=r.rolling(36,min_periods=24).std().shift(1).values[ev]
print("median monthly vol",np.nanmedian(vol)); live=~np.isnan(yy)
def cost(f,bp):  # one-way cost per unit of notional traded, positions f/s2/vol per unit of 1/gamma; entry excluded for all rules
    w=np.where(live,f/s2/vol,np.nan); d=np.abs(np.diff(w,axis=0)); return 12e3*bp/1e4*np.r_[0,np.nansum(d,axis=1)]
for bp in (0,10,25,50):
    V={k:U[k]-cost(F[k],bp) for k in U}
    for k in V:
        d=V["filter_partial"]-V[k]; bs=d[BI].sum(1)/bn; s=V["schedule_partial"]-V[k]; b2=s[BI].sum(1)/bn; rows.append([bp,k,V[k].sum()/n.sum(),d.sum()/n.sum(),*np.percentile(bs,[2.5,97.5]),bs.std(),s.sum()/n.sum(),*np.percentile(b2,[2.5,97.5]),12*np.nansum(np.abs(np.diff(np.where(live,F[k]/s2/vol,np.nan),axis=0)))/n.sum()])
o=pd.DataFrame(rows,columns="bp rule util gap lo hi se sgap slo shi turn".split()); o.to_csv(f"../results/x7_rules_{tag}.csv",index=False); print(o[o.bp.isin([0,25])].round(2).to_string())
cum=pd.DataFrame({k:np.cumsum(U[k])/n.mean()/12 for k in U},index=R["idx"].year+(R["idx"].month-1)/12); cum.to_csv(f"../results/x7_cum_{tag}.csv")
if src=="op":
    from scipy.stats import norm
    z=o[(o.bp==0)&(o.rule=="schedule_partial")].iloc[0]; m=pd.read_csv("../results/e5_implied.csv").set_index("filter_minus").loc["schedule_partial"]; pw=lambda s:norm.sf(1.96-m.model_mean/s)+norm.cdf(-1.96-m.model_mean/s); mult=((1.96+.8416)*z.se/m.model_mean)**2
    print("X9 se %.1f implied %.1f power %.2f; sample multiple for 80%% power %.1f (%.0f years)"%(z.se,m.model_mean,pw(z.se),mult,30*mult)); pd.Series(dict(se=z.se,implied=m.model_mean,power=pw(z.se),years=30*mult)).to_csv("../results/x9_power.csv")

assert abs(cum['filter_partial'].iloc[-1]/(T/12)-U['filter_partial'].sum()/n.sum())<1e-6   # end point agrees with the table
