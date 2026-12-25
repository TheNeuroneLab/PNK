"""Referee V1/V2: static types + common decay, revival. usage: r1_rivals.py src fit | test NAME B
Same likelihood, panel and resampling as e3_models.py."""
import sys; ARG=sys.argv[:]; sys.argv=[ARG[0],ARG[1],"36","0","t"]
from e3_models import *
import engine, e3_models
def mix(Y0,b,pi0,lam,dl,q,eta=0.,scale=1.):   # compiled version of e3_models.mix, returns T x 1
    N=len(th); f=lambda z,t=float:np.ascontiguousarray(z,t); y_,o,p,A,W=f(Y0),f(ok,np.uint8),f(post,np.uint8),f((b*th)[:,None]),np.ones((N,1)); sc=None if np.ndim(scale)==0 else f(np.broadcast_to(scale,Y0.shape)); ll=np.zeros(T); v=lambda z:None if z is None else z.ctypes.data
    engine._L(T,N,1,v(y_),v(o),v(p),v(A),v(W),v(sc),pi0,lam,eta,dl,ex(q[0]),2+ex(q[1]),v(ll),None,None); return ll[:,None]
e3_models.mix=mix
for k,v in list(M.items()):   # rebind lambdas defined in e3_models to the compiled version
    v[0].__globals__["mix"]=mix
q0=[.25,1.5]; D0=[.28,.2,-2.,1.1]
M["types + age decay"]=(lambda Y0,x,q:mix(Y0,ex(x[0]),sg(x[1]),0.,sg(x[2]),q,scale=ex(-ex(x[3])*age)),[[.2,0.,1.,-4.],[0.,-.5,2.,-3.2],[-.3,-5.,0.,-3.2]])
M["types + calendar decay"]=(lambda Y0,x,q:mix(Y0,ex(x[0]),sg(x[1]),0.,sg(x[2]),q,scale=ex(-ex(x[3])*cal)),[[.5,0.,1.,-4.],[.5,-.5,2.,-3.3],[.3,-5.,0.,-3.3]])
M["types + publication step"]=(lambda Y0,x,q:mix(Y0,ex(x[0]),sg(x[1]),0.,sg(x[2]),q,scale=np.where(pub,sg(x[3]),1.)),[[.2,0.,1.,1.],[0.,-1.,1.,.5]])
M["death + age decay"]=(lambda Y0,x,q:mix(Y0,ex(x[0]),sg(x[1]),ex(x[2]),sg(x[3]),q,scale=ex(-ex(x[4])*age)),[D0+[-6.],D0+[-3.5],[0.,-1.,-4.,1.5,-3.5]])
M["death + calendar decay"]=M["partial death + calendar"]
def fitm(k,Yv,starts):   # local copy so that workers see the added models
    f=M[k][0]; Y0=np.where(ok,Yv,0); best=None
    for s in starts:
        o=lambda x:-f(Y0,x[:-nq],x[-nq:]).sum()/n+1e-8*np.sum(np.square(x)); q=minimize(o,s,method="L-BFGS-B",bounds=[(-9,6)]*len(s),options=dict(ftol=1e-11,maxiter=400))
        if best is None or q.fun<best.fun: best=q
    return best.x,f(Y0,best.x[:-nq],best.x[-nq:])
def nice(k,x):
    n=[ex(x[0]),sg(x[1])]; return dict(zip({"types":["b","pi0","dl","g"],"death":["b","pi0","lam","dl","g"],"parti":["b","pi0","lam","dl","eta/g"]}[k[:5]],[ex(x[0]),sg(x[1])]+([sg(x[2]),ex(x[3])] if k[:5]=="types" else [ex(x[2]),sg(x[3])]+([ex(x[4])] if len(x)>6 else []))))
if __name__=="__main__":
    tag=src.replace(":","_"); mode=ARG[2]
    if mode=="fit":
        ks=["static types","partial death","types + age decay","types + calendar decay","death + age decay","death + calendar decay","partial death + revival"]+([] if src.startswith("jkp") else ["types + publication step"])
        jobs=[(k,s+q0) for k in ks for s in M[k][1]]; R={}
        for (k,s),r in zip(jobs,Parallel(-1)(delayed(fitm)(k,y0,[s]) for k,s in jobs)):
            if k not in R or r[1].sum()>R[k][1].sum(): R[k]=r
        rng=np.random.default_rng(3); g=rng.integers(0,T,(4000,T//L+1)); I=((g[:,:,None]+np.arange(L))%T).reshape(4000,-1)[:,:T]; rows=[]
        for k in ks:
            x,l=R[k]; d=(R["partial death"][1]-l).sum(1); lo,hi=np.percentile(d[I].sum(1),[2.5,97.5]); rows.append([k,len(x),l.sum(),d.sum(),lo,hi]); print("%-26s k=%d ll %.1f death-minus-row %.1f [%.1f,%.1f]"%tuple(rows[-1]),{a:round(float(b),4) for a,b in nice(k,x).items()} if len(x)>5 else "")
        pd.DataFrame(rows,columns="model k ll gap lo hi".split()).to_csv(f"../results/r1_{tag}.csv",index=False); pd.to_pickle({k:R[k][0] for k in ks},f"../results/r1_{tag}.pkl")
    else:
        # H0 model simulated from its fit, H1 re-estimated. Residual rows resampled in 24-month blocks for all factors jointly.
        h0,h1,B=ARG[3],ARG[4],int(ARG[5]); P=pd.read_pickle(f"../results/r1_{tag}.pkl"); x=P[h0]; l0,l1=(fitm(k,y0,[list(P[k])])[1].sum() for k in (h0,h1)); obs=2*(l1-l0)
        E=np.where(ok,y0,np.nan); E=E-np.nanmean(E,0); b,pi0=ex(x[0]),sg(x[1])
        def draw(g):
            I=((g.integers(0,T,T//L+1)[:,None]+np.arange(L))%T).ravel()[:T]; e=E[I].copy(); N=len(th)
            for j in range(N): m=np.isnan(e[:,j]); e[m,j]=g.choice(E[~np.isnan(E[:,j]),j],m.sum())
            sc=1.
            if h0.startswith("types") or h0=="static types":
                dl=sg(x[2]); X=np.broadcast_to(g.random(N)>pi0,y0.shape); 
                if h0!="static types": gm=ex(x[3]); sc=ex(-gm*age) if "age" in h0 else ex(-gm*cal) if "cal" in h0 else np.where(pub,sg(x[3]),1.)
            else:
                lam,dl=ex(x[2]),sg(x[3]); life=np.where(g.random(N)<pi0,0,g.exponential(12/lam,N)); X=(np.cumsum(post,0)-1)<life
                if "decay" in h0: sc=ex(-ex(x[4])*(age if "age" in h0 else cal))
            return np.where(ok,b*th*sc*np.where(X,1,1-dl)+e,np.nan)
        def null(s):
            Yv=draw(np.random.default_rng([s,77])); a=fitm(h0,Yv,[list(x)]); st=[list(P[h1])]
            if h1=="partial death + revival": st=[list(a[0][:4])+[-7.]+list(a[0][-nq:]),list(P[h1])]
            elif h1.startswith("death +") and h0.startswith("types"): z=a[0]; st=[[z[0],z[1],-6.,z[2],z[3]]+list(z[-nq:]),list(P[h1])]
            c=fitm(h1,Yv,st); return 2*(c[1].sum()-a[1].sum())
        nl=np.array(Parallel(-1)(delayed(null)(s) for s in range(B))); p=(1+(nl>=obs).sum())/(1+B)
        r=dict(h0=h0,h1=h1,obs=obs,B=B,p=p,med=float(np.median(nl)),q95=float(np.percentile(nl,95)),q99=float(np.percentile(nl,99)),sd=float(nl.std())); print(src,r); json.dump(r,open(f"../results/r1_test_{tag}_{h0}_{h1}.json".replace(" ","").replace("+","-"),"w"))
