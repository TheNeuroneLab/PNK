"""V9b: Table 3 intervals with every model re-estimated in every replication (exponential weights on 24-month calendar blocks). usage: src B"""
import sys; A=sys.argv[:]; BB=int(A[2]); sys.argv=[A[0],A[1]]
from r1_rivals import *
KS=["no premium","constant haircut","publication step","smooth decay","calendar decay","static types"]+([] if src.startswith("jkp") else ["types + publication step"])+["types + age decay","types + calendar decay","full death","partial death","death + calendar decay","partial death + revival"]
def fw(k,w,starts):
    f=M[k][0]; Y0=np.where(ok,y0,0); best=None
    for s in starts:
        o=lambda x:-(w@f(Y0,x[:-nq],x[-nq:]).sum(1))/n+1e-8*np.sum(np.square(x)); q=minimize(o,s,method="L-BFGS-B",bounds=[(-9,6)]*len(s),options=dict(ftol=1e-10,maxiter=300))
        if best is None or q.fun<best.fun: best=q
    return best.x,-best.fun*n
def allfit(w,X):
    r={k:fw(k,w,[list(X[k])]+([[-.78,-5.,0.]+list(X[k][-nq:])] if k=="static types" else [])) for k in KS}; a=r["static types"][0]; f=r["full death"][0]
    best=lambda k,st:max(r[k],fw(k,w,st),key=lambda z:z[1]); r["partial death"]=best("partial death",[[a[0],a[1],-7.,a[2]]+list(a[-nq:]),list(f[:3])+[4.]+list(f[3:])]); d=r["partial death"][0]; c=r["types + calendar decay"][0]; q=list(d[-nq:])
    r["death + calendar decay"]=best("death + calendar decay",[list(d[:4])+[-7.]+q,[c[0],c[1],-7.,c[2],c[3]]+list(c[-nq:])]); r["partial death + revival"]=best("partial death + revival",[list(d[:4])+[-7.]+q]); return r
def rep(s,X): w=np.repeat(np.random.default_rng([s,9]).exponential(size=T//24+1),24)[:T]; r=allfit(w/w.mean(),X); return {k:r["partial death"][1]-v[1] for k,v in r.items()}
if __name__=="__main__":
    J=[(k,s+q0) for k in KS for s in M[k][1]]; X={}
    for (k,s),r in zip(J,Parallel(-1)(delayed(fw)(k,np.ones(T),[s]) for k,s in J)):
        if k not in X or r[1]>X[k][1]: X[k]=r
    X={k:v[0] for k,v in X.items()}; R0=allfit(np.ones(T),X); X={k:v[0] for k,v in R0.items()}; O=pd.DataFrame(Parallel(-1)(delayed(rep)(s,X) for s in range(BB)))
    o=pd.DataFrame(dict(k=pd.Series({k:len(X[k]) for k in KS}),gap=pd.Series({k:R0["partial death"][1]-v[1] for k,v in R0.items()}),lo=O.quantile(.025),hi=O.quantile(.975),med=O.median(),le0=(O<=1e-6).mean())).loc[KS]; o.to_csv(f"../results/r5_reboot_{src.replace(':','_')}.csv"); print(src,"B",BB); print(o.round(2).to_string())
