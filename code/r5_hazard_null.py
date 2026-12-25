"""V9a: p-values for the hazard table from the simulated null (common constant hazard, resampled residual rows). usage: B"""
import sys; BB=int(sys.argv[1]); sys.argv=[sys.argv[0],"0"]
import lik2mod
exec(open("x4_hazard.py").read().split("names=["+'"common"')[0]); ll_py=ll
def ll(x,mode,g):   # compiled version of x4_hazard.ll
    b,pi0,dl,s2,nu=ex(x[0]),sg(x[1]),sg(x[2]),ex(x[3]),2+ex(x[4]); k=ex(x[-1]) if mode=="weibull" else 1.; lam=ex(np.asarray(x[5:5+g.max()+1]))[g]; ag=np.maximum(age,0); return lik2mod.run(Y0,ok,post,b*th,ex(-lam*((ag+1/12)**k-ag**k)) if k!=1. else np.broadcast_to(ex(-lam/12),y.shape),pi0,dl,s2,nu)
NM=["weibull","data","tstat","era"]; L=24
def fitY(name,yv,x0):
    g=G["common"] if name=="weibull" else G[name]; global Y0; Y0=np.where(ok,yv,0)
    q=minimize(lambda x:-ll(x,name,g).sum()/n+1e-8*np.sum(np.square(x)),x0,method="L-BFGS-B",bounds=[(-9,6)]*5+[(-9,2)]*(g.max()+1)+([(-2,1.5)] if name=="weibull" else []),options=dict(ftol=1e-10)); return q.x,-q.fun*n
def ext(k,x): return list(x[:5])+[x[5]]*(1 if k=="weibull" else G[k].max()+1)+([0.] if k=="weibull" else [])
def lrs(yv,st): a=fitY("common",yv,st); return [2*(max(fitY(k,yv,ext(k,a[0]))[1],a[1])-a[1]) for k in NM],a[0]
def null(s,x):
    g=np.random.default_rng([s,5]); N=len(th); I=((g.integers(0,T,T//L+1)[:,None]+np.arange(L))%T).ravel()[:T]; E=np.where(ok,y,np.nan); E=E-np.nanmean(E,0); e=E[I].copy()
    for j in range(N): m=np.isnan(e[:,j]); e[m,j]=g.choice(E[~np.isnan(E[:,j]),j],m.sum())
    b,pi0,dl,lam=ex(x[0]),sg(x[1]),sg(x[2]),ex(x[5]); life=np.where(g.random(N)<pi0,0,g.exponential(12/lam,N)); X=(np.cumsum(post,0)-1)<life
    return lrs(np.where(ok,b*th*np.where(X,1,1-dl)+e,np.nan),list(x))[0]
if __name__=="__main__":
    x0=np.array([-.1,-.8,1.4,.27,.84,-2.9]); assert abs(ll(x0,"common",G["common"]).sum()-ll_py(x0,"common",G["common"]).sum())<1e-6
    obs,x=lrs(y,list(x0)); A=np.array(Parallel(-1)(delayed(null)(s,x) for s in range(BB))); o=pd.DataFrame(dict(split=NM,lr=obs,p=[(1+(A[:,i]>=obs[i]).sum())/(BB+1) for i in range(4)],q50=np.median(A,0),q95=np.percentile(A,95,axis=0))); o.to_csv("../results/r5_hazard_null.csv",index=False); print(o.round(3).to_string())
