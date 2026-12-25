"""One likelihood engine for every rival rule.  Spec = flags: F fixed size b*th | S random size: true Sharpe | th ~ N(w th+(1-w) m, w/n), w=om2/(om2+1/n)
 M short-run factor momentum: mean += ph1*y[t-1] + ph2*mean(y[t-12..t-2])
 T permanent types | D death | R revival (with D) | A common decay with age | C common decay with calendar time (since 1980).
 y = size*decay*(1-dl*(1-X)) + e, e Student-t."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
sg=lambda x:1/(1+np.exp(-x)); ex=np.exp; Z,WZ=np.polynomial.hermite_e.hermegauss(9); WZ=WZ/WZ.sum()
def start(sp):
    x=[-.1] if "F" in sp else [.06,np.log(.10)]
    if "D" in sp: x=x+[-.8,-2.9,1.2]
    if "T" in sp: x=x+[0.,1.]
    if "R" in sp: x=x+[-3.5]
    if "A" in sp: x=x+[-3.5]
    if "C" in sp: x=x+[-3.6]
    if "M" in sp: x=x+[.05,.05]
    return x+[.25,.9]
def lagx(y):
    z=np.nan_to_num(y); l1=np.vstack([np.zeros((1,y.shape[1])),z[:-1]]); c=np.cumsum(np.vstack([np.zeros((12,y.shape[1])),l1]),0); return l1,(c[12:]-c[:-12]-l1)/11
def unpack(sp,x):
    x=list(x); p={}
    if "F" in sp: p["b"]=ex(x.pop(0))
    else: p["m"]=x.pop(0); p["om"]=ex(x.pop(0))
    p["pi0"]=0.; p["lam"]=0.; p["dl"]=0.; p["eta"]=0.; p["g"]=0.
    if "D" in sp: p["pi0"]=sg(x.pop(0)); p["lam"]=ex(x.pop(0)); p["dl"]=sg(x.pop(0))
    if "T" in sp: p["pi0"]=sg(x.pop(0)); p["dl"]=sg(x.pop(0))
    if "R" in sp: p["eta"]=ex(x.pop(0))
    if "A" in sp or "C" in sp: p["g"]=ex(x.pop(0))
    if "M" in sp: p["ph1"]=x.pop(0); p["ph2"]=x.pop(0)
    p["s2"]=ex(x[0]); p["nu"]=2+ex(x[1]); return p
def nodes(p,th,n):
    if "b" in p: return (p["b"]*th)[:,None],np.ones(1)
    w=p["om"]**2/(p["om"]**2+1/n); return (w*th+(1-w)*p["m"])[:,None]+np.sqrt(w/n)[:,None]*Z,WZ
def forward(sp,p,y,post,th,n,yrf,want=True):
    """returns LL, forecast F (T x N) given data to t-1, prob alive"""
    ok=post&~np.isnan(y); Y0=np.where(ok,y,0.); A,W=nodes(p,th,n); T,N=y.shape
    if "M" in sp: l1,l2=lagx(y); X=p["ph1"]*l1+p["ph2"]*l2; Y0=Y0-X
    else: X=None
    G=len(W); s2,nu=p["s2"],p["nu"]; c=s2*(nu-2)/nu; k0=gammaln((nu+1)/2)-gammaln(nu/2)-.5*np.log(np.pi*nu*c)
    age=(np.cumsum(post,0)-1)/12.; sc=ex(-p["g"]*age) if "A" in sp else ex(-p["g"]*np.maximum(yrf-1980,0))[:,None]*np.ones((1,N)) if "C" in sp else np.ones((T,N))
    two=p["dl"]>0; q=ex(-p["lam"]/12); r=1-ex(-p["eta"]/12); d=lambda e:-(nu+1)/2*np.log1p(e*e/(nu*c))
    a=np.tile(W*(1-p["pi0"]),(N,1)); b=np.tile(W*p["pi0"],(N,1)); LL=0.; F=np.full((T,N),np.nan); P=np.full((T,N),np.nan); dl=p["dl"]; ll=np.zeros(N)
    for t in range(T):
        u=post[t]
        if not u.any(): continue
        s=sc[t][:,None]
        if want: tot=(a+b).sum(1); F[t]=np.where(u,(s*A*(a+(1-dl)*b)).sum(1)/tot+(0 if X is None else X[t]),np.nan); P[t]=np.where(u,a.sum(1)/tot,np.nan)
        o=ok[t]
        if o.any():
            yt=Y0[t][:,None]; da=d(yt-s*A); 
            if two: db=d(yt-(1-dl)*s*A); M=np.maximum(da,db).max(1,keepdims=True); na=a*ex(da-M); nb=b*ex(db-M)
            else: M=da.max(1,keepdims=True); na=a*ex(da-M); nb=b
            z=(na+nb).sum(1); ll+=np.where(o,np.log(z)+M[:,0],0.); a=np.where(o[:,None],na/z[:,None],a); b=np.where(o[:,None],nb/z[:,None],b)
        a2=a*q+b*r; b2=b*(1-r)+a*(1-q); a=np.where(u[:,None],a2,a); b=np.where(u[:,None],b2,b)
    return ll+k0*ok.sum(0),F,P
import ctypes,os
_L=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),"lik.dylib")).lik; _d=ctypes.c_double; _p=ctypes.c_void_p; _L.argtypes=[ctypes.c_int]*3+[_p]*6+[_d]*6+[_p]*3; _L.restype=None
def cforward(sp,p,y,post,th,n,yrf,want=False,lag=None):
    """C version of forward: returns ll per month, F, P"""
    ok=post&~np.isnan(y); T,N=y.shape; A,W=nodes(p,th,n); G=len(W); Y0=np.where(ok,y,0.); X=None
    if "M" in sp: l1,l2=lag if lag is not None else lagx(y); X=p["ph1"]*l1+p["ph2"]*l2; Y0=Y0-X
    sc=None
    if "A" in sp: sc=ex(-p["g"]*(np.cumsum(post,0)-1)/12.)
    elif "C" in sp: sc=ex(-p["g"]*np.maximum(yrf-1980,0))[:,None]*np.ones((1,N))
    A=np.ascontiguousarray(np.broadcast_to(A,(N,G)),float); W=np.ascontiguousarray(np.broadcast_to(W,(N,G)),float); Y0=np.ascontiguousarray(Y0,float); o=np.ascontiguousarray(ok,np.uint8); q=np.ascontiguousarray(post,np.uint8); ll=np.zeros(T); F=np.full((T,N),np.nan) if want else None; P=np.full((T,N),np.nan) if want else None; v=lambda z:None if z is None else z.ctypes.data
    _L(T,N,G,v(Y0),v(o),v(q),v(A),v(W),v(sc),p["pi0"],p["lam"],p["eta"],p["dl"],p["s2"],p["nu"],v(ll),v(F),v(P))
    if want and X is not None: F=F+X
    return ll,F,P
def fit(sp,y,post,th,n,yrf,x0=None,maxiter=200):
    m=(post&~np.isnan(y)).sum(); r=post.any(1); y,post,yrf=y[r],post[r],yrf[r]; best=None; lag=lagx(y) if 'M' in sp else None
    for s in (x0 if x0 is not None else [start(sp)]):
        f=lambda x:-cforward(sp,unpack(sp,x),y,post,th,n,yrf,False,lag)[0].sum()/m+1e-8*np.sum(np.square(x)); g=minimize(f,s,method="L-BFGS-B",bounds=[(-9,6)]*len(s),options=dict(ftol=1e-9,maxiter=maxiter))
        if best is None or g.fun<best.fun: best=g
    return best.x,-best.fun*m
