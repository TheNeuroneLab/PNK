"""Real-time forecasts of all rules. usage: rtx.py src pub(0|1).  pub=1: trade a factor only after its publication year, estimate only on published factors."""
import numpy as np, pandas as pd, sys, time
from joblib import Parallel, delayed
from engine import *; from panels import get
SP=["FD","SD","S","SA","FA","FT","FM","FDM","SDM","SM"]
if __name__=="__main__":
    src,pb=sys.argv[1],int(sys.argv[2]); Y,post,pubm,info=get(src); y=Y.values; th=info.th.values; n=info.n_is.values.astype(float); yr=Y.index.year.values; yf=yr+(Y.index.month.values-1)/12; pyr=info.Year.values
    tr=pubm if pb else post; ok=tr&~np.isnan(y); cum=np.cumsum(ok,0); first=next(q for q in range(max(1970,yr.min()+1),2020) if (cum[yr<q][-1]>=60).sum()>=30); years=list(range(first,yr.max()+1)); ev=np.isin(yr,years); age=(np.cumsum(post,0)-1)/12.
    def use(q): return (pyr<q-0) if pb else np.ones(len(th),bool)
    def chain(sp,seg):
        out=[]; x=None; PR={}
        for i,q in enumerate(seg):
            u=use(q); a=yr<q; st=[x] if x is not None else []; st+= [start(sp)] if (x is None or i%4==0) else []
            x,_=fit(sp,y[a][:,u],post[a][:,u],th[u],n[u],yf[a],st); p=unpack(sp,x); PR[q]=p; up=yr<=q; k=(yr==q).sum(); _,F,P=cforward(sp,p,y[up],post[up],th,n,yf[up],True); r={sp:F[-k:]}
            if "D" in sp:
                A,W=nodes(p,th,n); m=(A*W).sum(1); S=(1-p["pi0"])*ex(-p["lam"]*np.maximum(age[yr==q],0)); mom=0.
                if "M" in sp: l1,l2=lagx(y[up]); mom=(p["ph1"]*l1+p["ph2"]*l2)[-k:]
                r["sched_"+sp]=m*(1-p["dl"]*(1-S))+mom; r["never_"+sp]=np.broadcast_to(m,F[-k:].shape); r["P_"+sp]=P[-k:]
            out.append(r)
        return {k:np.vstack([o[k] for o in out]) for k in out[0]},PR
    t0=time.time(); segs=[years[i:i+8] for i in range(0,len(years),8)]; J=[(s,g) for s in sorted(SP,key=lambda z:-len(z)*('S' in z)) for g in segs]; R=dict(zip([(s,g[0]) for s,g in J],Parallel(-1)(delayed(chain)(*j) for j in J))); F={}; PAR={}
    for sp in SP:
        q=[R[sp,g[0]] for g in segs]; F.update({k:np.vstack([z[0][k] for z in q]) for k in q[0][0]}); PAR[sp]={y0:v for z in q for y0,v in z[1].items()}
    r60=pd.DataFrame(np.where(post&~np.isnan(y),y,np.nan)).rolling(60,min_periods=12).mean().shift(1).values; hc=[];s2=[];bins=[]
    B=np.array([0,3,7,12,20,100])
    for q in years:
        u=use(q); o=(post&~np.isnan(y))[yr<q]&u; v=y[yr<q][o]; t=np.broadcast_to(th,o.shape)[o]; ag=age[yr<q][o]; h=(v@t)/(t@t); hb=[(v[g]@t[g]+h*20*np.mean(t**2)*12)/(t[g]@t[g]+20*np.mean(t**2)*12) if g.any() else h for g in ((ag>=B[i])&(ag<B[i+1]) for i in range(5))]
        k=(yr==q).sum(); hc+= [h*th]*k; s2+=[np.mean((v-h*t)**2)]*k; bins+=[np.array(hb)[np.clip(np.digitize(a,B)-1,0,4)]*th for a in np.maximum(age[yr==q],0)]
    hc=np.array(hc); F["raw_is"]=np.broadcast_to(th,hc.shape); F["haircut"]=hc; F["age_bins"]=np.array(bins); z=r60[ev]; F["trail60"]=np.where(np.isnan(z),hc,z)
    yy=np.where((tr&~np.isnan(y))[ev],y[ev],np.nan)
    pd.to_pickle(dict(F=F,yy=yy,y=y[ev],PAR=PAR,years=years,info=info,s2=np.array(s2)[:,None],idx=Y.index[ev],hist=(y,yr)),f"../results/rtx_{src.replace(':','_')}_{pb}.pkl"); print(src,pb,"N",len(th),"from",first,"%.0fs"%(time.time()-t0))
