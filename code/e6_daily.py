"""Does sampling daily, with a fat-tailed likelihood, cut the price of unobserved death? Implanted deaths in real daily returns."""
import numpy as np, pandas as pd, pyarrow.parquet as pq, os, json
from joblib import Parallel, delayed
from scipy.special import digamma, gammaln
from scipy.optimize import minimize
f="../data/raw/daily_ls.parquet"
if not os.path.exists(f):
    d=pq.read_table("../data/raw/daily.parquet",filters=[("port","==","LS")],columns=["signalname","date","ret"]).to_pandas(); d["ret"]=d.ret.astype("float32"); d.to_parquet(f)
d=pd.read_parquet(f); Z=[]; ac=[]
for c,g in d.groupby("signalname"):
    r=g.sort_values("date").ret.dropna(); v=(r**2).ewm(halflife=21).mean().pow(.5).shift(1); z=(r/v)[252:].replace([np.inf,-np.inf],np.nan).dropna()
    if len(z)<5000 or z.std()>3: continue
    z=(z-z.mean())/z.std(); m=z.values[:len(z)//21*21].reshape(-1,21).sum(1); ac.append(m.var()/21); Z.append(z.values.astype("float32"))
VR=np.mean(ac); allz=np.concatenate([z[::7] for z in Z])
q=minimize(lambda x:-np.mean(gammaln((x[0]+1)/2)-gammaln(x[0]/2)-.5*np.log(np.pi*x[0]*x[1])-(x[0]+1)/2*np.log1p(allz**2/x[0]/x[1])),[5,.6],bounds=[(2.05,50),(.05,3)]); nu,sc=q.x; J=(nu+1)/(nu+3)/sc
print("factors",len(Z),"21-day variance ratio median %.2f mean %.2f"%(np.median(ac),VR),"nu %.2f scale2 %.2f Fisher info J %.2f"%(nu,sc,J))
def run(D,lam,s):
    g=np.random.default_rng(s); n=100; M=int(12*min(5/lam,120)); N=M*21; k=N//504+1; e=np.empty((N,n),"float32"); vr=np.empty(n)
    for i in range(n):
        j=g.integers(len(Z)); z=Z[j]; vr[i]=ac[j]; st=g.integers(0,len(z)-504,k); e[:,i]=z[(st[:,None]+np.arange(504)).ravel()[:N]]
    dd=D/252**.5; tau=g.exponential(252/lam,n); sd=np.sqrt(vr); C={}
    X=(np.arange(N)[:,None]<tau); y=dd*X*sd+e       # Sharpe D per year measured at the monthly horizon
    def go(llr,step,per):
        p=np.ones(n); c=np.zeros(n); q=np.exp(-lam/per)
        for t in range(len(llr)): c+=.5*D*D/per*(X[t*step]-p)**2; l=np.exp(llr[t]); p=p*l/(p*l+1-p)*q
        return c.mean()
    mm=y.reshape(M,21,n).sum(1)/21**.5/sd; dm=D/12**.5; C["monthly Gaussian"]=go(dm*mm-dm*dm/2,21,12)
    a=dd*sd; C["daily Gaussian"]=go((a*y-a*a/2)/vr,1,252)
    tl=lambda x:-(nu+1)/2*np.log1p(x*x/nu/sc); C["daily Student-t"]=go((tl(y-a)-tl(y))/vr,1,252)
    return C
out=[]
with Parallel(4) as P:
    for lam in (.05,.13):
        for D in (.3,.5,.7,1.):
            R=pd.DataFrame(P(delayed(run)(D,lam,s) for s in range(24))); r=D*D/2/lam; f=lambda r:np.log(r)+digamma(1+1/r)
            out.append([lam,D,r,f(r),f(J*r)/J,*R.mean(),*(R.std()/24**.5)]); print(np.round(out[-1],3),flush=True)
pd.DataFrame(out,columns=["lam","drop","rho","theory_gauss","theory_t","m_gauss","d_gauss","d_t","se1","se2","se3"]).to_csv("../results/e6_daily.csv",index=False); json.dump(dict(nu=nu,J=J,VR=VR,N=len(Z)),open("../results/e6_meta.json","w"))
