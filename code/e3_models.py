"""Rival descriptions of post-sample premia. usage: e3_models.py src win B gauss|t"""
import numpy as np, pandas as pd, sys, json
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import gammaln
from data import panel
src,win,B,dist=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; L=24
Y,post,info=panel(src,win); y0=Y.values; th=info.th.values; r=post.any(axis=1); y0,post=y0[r],post[r]; ok=post&~np.isnan(y0); T=len(y0); n=ok.sum()
yr=Y.index.year.values[r]+(Y.index.month.values[r]-1)/12; age=(np.cumsum(post,0)-1)/12.; pub=(yr[:,None]>=info.Year.values+1); cal=np.maximum(yr[:,None]-1980,0)
sg=lambda x:1/(1+np.exp(-x)); ex=np.exp
def ld(e,q):  # log density; q=(log s2[,log(nu-2)])
    if dist=="gauss": return -.5*e*e/ex(q[0])-.5*np.log(2*np.pi*ex(q[0]))
    nu=2+ex(q[1]); s2=ex(q[0])*(nu-2)/nu; return gammaln((nu+1)/2)-gammaln(nu/2)-.5*np.log(np.pi*nu*s2)-(nu+1)/2*np.log1p(e*e/nu/s2)
Q0=[.25] if dist=="gauss" else [.25,1.5]; nq=len(Q0)
def mix(Y0,b,pi0,lam,dl,q,eta=0.,scale=1.):
    a=b*th*scale; A=ld(Y0-a,q); D=ld(Y0-(1-dl)*a,q); M=np.maximum(A,D); A=ex(A-M); D=ex(D-M); p=np.full(len(th),1-pi0); LL=np.zeros(Y0.shape); ql=ex(-lam/12); qe=1-ex(-eta/12)
    for t in range(T):
        if not post[t].any(): continue
        m=p*A[t]+(1-p)*D[t]; LL[t]=np.where(ok[t],np.log(m)+M[t],0); p=np.where(ok[t],p*A[t]/m,p); p=np.where(post[t],p*ql+(1-p)*qe,p)
    return LL
S=lambda Y0,mu,q:np.where(ok,ld(Y0-mu,q),0)
M={"no premium":(lambda Y0,x,q:S(Y0,0,q),[[]]),
"constant haircut":(lambda Y0,x,q:S(Y0,ex(x[0])*th,q),[[-.78]]),
"publication step":(lambda Y0,x,q:S(Y0,ex(x[0])*th*np.where(pub,sg(x[1]),1),q),[[-.4,.5]]),
"smooth decay":(lambda Y0,x,q:S(Y0,ex(x[0])*th*ex(-ex(x[1])*age),q),[[-.3,-3.2]]),
"calendar decay":(lambda Y0,x,q:S(Y0,ex(x[0])*th*ex(-ex(x[1])*cal),q),[[.3,-3.3]]),
"static types":(lambda Y0,x,q:mix(Y0,ex(x[0]),sg(x[1]),0.,sg(x[2]),q),[[.2,0.,1.],[-.78,-5.,0.],[-.3,0.,2.],[-.5,-1.,3.]]),
"full death":(lambda Y0,x,q:mix(Y0,ex(x[0]),sg(x[1]),ex(x[2]),1.,q),[[-.36,-2.6,-3.2],[0.,0.,-2.5]]),
"partial death":(lambda Y0,x,q:mix(Y0,ex(x[0]),sg(x[1]),ex(x[2]),sg(x[3]),q),[[.28,.2,-2.,1.1],[-.3,-2.,-3.,3.]]),
"partial death + calendar":(lambda Y0,x,q:mix(Y0,ex(x[0]),sg(x[1]),ex(x[2]),sg(x[3]),q,scale=ex(-ex(x[4])*cal)),[[.28,.2,-2.,1.1,-5.],[.5,0.,-2.5,1.,-3.5]]),
"partial death + revival":(lambda Y0,x,q:mix(Y0,ex(x[0]),sg(x[1]),ex(x[2]),sg(x[3]),q,eta=ex(x[4])),[[.28,.2,-2.,1.1,-4.],[.28,.2,-1.,1.1,-2.]])}
def fitm(k,Yv=y0,starts=None):
    f,st=M[k]; Y0=np.where(ok,Yv,0); best=None
    for s in (starts or [list(a)+Q0 for a in st]):
        o=lambda x:-f(Y0,x[:-nq],x[-nq:]).sum()/n+1e-8*np.sum(np.square(x)); q=minimize(o,s,method="L-BFGS-B",bounds=[(-9,6)]*len(s),options=dict(ftol=1e-11,maxiter=400))
        if best is None or q.fun<best.fun: best=q
    return best.x,f(Y0,best.x[:-nq],best.x[-nq:])
if __name__=="__main__":
    R=dict(zip(M,Parallel(-1)(delayed(fitm)(k) for k in M)))
    def better(ext):   # restarts from nested solutions
        for k,(x,l) in zip(ext,Parallel(-1)(delayed(fitm)(k,y0,v) for k,v in ext.items())):
            if l.sum()>R[k][1].sum(): R[k]=(x,l)
    xs,xf=list(R["static types"][0]),list(R["full death"][0]); better({"partial death":[xs[:2]+[-8.]+xs[2:],xf[:3]+[5.]+xf[3:]]})
    x0=list(R["partial death"][0]); better({k:[x0[:4]+[-8.]+x0[4:]] for k in ("partial death + calendar","partial death + revival")})
    ll={k:R[k][1].sum() for k in M}
    # nesting: anything nesting must not be worse
    for big,small in [("static types","constant haircut"),("partial death","static types"),("partial death","full death"),("partial death + revival","partial death"),("partial death + calendar","partial death")]:
        assert ll[big]>=ll[small]-.5,(big,small,ll[big],ll[small])
    rng=np.random.default_rng(3); g=rng.integers(0,T,(4000,T//L+1)); I=((g[:,:,None]+np.arange(L))%T).reshape(4000,-1)[:,:T]; rows=[]
    for k in M:
        d=(R["partial death"][1]-R[k][1]).sum(axis=1); lo,hi=np.percentile(d[I].sum(axis=1),[2.5,97.5]); rows.append([k,len(R[k][0]),ll[k],d.sum(),lo,hi]); print("%-25s k=%d ll %.1f gap %.1f [%.1f,%.1f]"%tuple(rows[-1]),np.round(R[k][0],2))
    pd.DataFrame(rows,columns="model k ll gap lo hi".split()).to_csv(f"../results/e3_{dist}_{src.replace(':','_')}_{win}.csv",index=False)
    # H0: static types, no death. Residual rows resampled in 24-month blocks.
    x=R["static types"][0]; b,pi0,dl=ex(x[0]),sg(x[1]),sg(x[2]); obs=2*(ll["partial death"]-ll["static types"]); E=np.where(ok,y0,np.nan); E=E-np.nanmean(E,0)
    def null(s):
        g=np.random.default_rng(s); I=((g.integers(0,T,T//L+1)[:,None]+np.arange(L))%T).ravel()[:T]; e=E[I].copy()
        for j in range(e.shape[1]): m=np.isnan(e[:,j]); e[m,j]=g.choice(E[~np.isnan(E[:,j]),j],m.sum())
        Yv=np.where(ok,b*th*np.where(g.random(len(th))>pi0,1,1-dl)+e,np.nan)
        a=fitm("static types",Yv,[list(x),[-.78,-5.,0.]+list(x[-nq:])]); xs=a[0]
        c=fitm("partial death",Yv,[[xs[0],xs[1],-6.,xs[2]]+list(xs[-nq:]),list(R["partial death"][0])]); return max(0,2*(c[1].sum()-a[1].sum()))
    if B:
        nl=np.array(Parallel(-1)(delayed(null)(s) for s in range(B))); p=(1+(nl>=obs).sum())/(1+B); print("death vs static types: 2dLL %.1f, null median %.1f 95%% %.1f 99%% %.1f p=%.4f"%(obs,np.median(nl),*np.percentile(nl,[95,99]),p))
        json.dump(dict(obs=obs,null95=np.percentile(nl,95),null99=np.percentile(nl,99),p=p,B=B),open(f"../results/e3_test_{dist}_{src.replace(':','_')}_{win}.json","w"))
