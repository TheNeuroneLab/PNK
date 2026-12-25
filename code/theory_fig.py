"""Exact curves for the extension figures and numbers quoted in the text."""
import numpy as np, json
from scipy.special import digamma, polygamma, gammaln, gammainc
from scipy import optimize, integrate
from theory_ext import C,H,crra
val=lambda r,g:np.log1p((g-1)*r/g)/(g-1); kap=lambda r,g:1-crra(r,g)/val(r,g)
def V0(r,p0):  # value kept when alive at the start with probability p0; E_P ln(1-p0+p0 a/G), law with P density
    a=1/r; q=lambda x:(1-p0+p0*a/x)*np.log(1-p0+p0*a/x)*np.exp(a*np.log(x)-x-gammaln(1+a)); return sum(integrate.quad(q,l,u,limit=400)[0] for l,u in ((0,1e-3),(1e-3,.1),(.1,1),(1,10),(10,80)))
if __name__=="__main__":
    r=1.8683; o={}
    o["m_half"]=optimize.brentq(lambda m:C(m*r)/m-C(r)/2,1,500); o["lossprob"]={x:float(1-gammainc(1/x,1/x)) for x in (.5,r,5,10,100)}; o["sdlog"]=float(polygamma(1,1/r)**.5); o["meanlog"]=float(-np.log(r)-digamma(1/r))
    o["H"]={x:float(H(x)) for x in (.5,r,10,100)}; o["H/C"]={x:float(H(x)/C(x)) for x in (.5,r,10,100)}
    o["breadth"]={n:float(n*C(10/n)) for n in (1,2,5,10,100)}; o["kap"]={g:[float(kap(x,g)) for x in (.5,r,5,20)] for g in (1.0001,2,5,10)}; o["crra5"]=float(crra(r,5)); o["val5"]=float(val(r,5)); o["lim5"]=float((np.log(.8)+5*gammaln(.8))/4)
    o["p0"]={p:1-(p*r-V0(r,p))/(p*r) for p in (1-1e-9,.69,.3107)}; o["sched_f"]={f:1-2/(1+f)+1/(2*f) for f in (.125,.25,.5,1,2,4)}
    print(json.dumps(o,indent=1))
