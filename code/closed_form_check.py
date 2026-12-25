import numpy as np, mpmath as mp
from scipy.special import digamma
from theory import *
mp.mp.dps=30
def V_mp(r):  # independent of the closed form: V=int_0^inf (1+s)^-a g(a s) ds, g(k)=(1+k)e^k E1(k)-1
    a=1/mp.mpf(r); g=lambda k:(1+k)*mp.exp(k)*mp.e1(k)-1
    h=lambda y: mp.e**y*(1+mp.e**y)**(-a)*g(a*mp.e**y); m=mp.log(r)
    return mp.quad(h,[-60,m-20,m-8,m-3,m,m+3,m+8,m+20,m+60])
bad=0; err=0; errq=0
for r in np.geomspace(.02,2000,25):
    c=mp.mpf(r)-V_mp(r); cf=mp.log(r)+mp.digamma(1+1/mp.mpf(r)); err=max(err,abs(c-cf)); errq=max(errq,abs(C_filter(r)-float(cf)))
    lo,hi=mp.log(1+mp.mpf(r)/2),mp.log(1+mp.mpf(r)*mp.exp(-mp.euler))
    if not lo<cf<hi: bad+=1; print("bound violated",r,lo,cf,hi)
print("30-digit max error of closed form:",mp.nstr(err,3),"| scipy quad error:",float(errq),"| bound violations:",bad)
print("one-shot exit: rho, C_stop, C_stop-2ln rho, p*rho")
for r in [1,10,100,1e3,1e4,1e5,1e6]:
    v,pb=V_stop(r); c=np.log(r)+digamma(1+1/r); print(f"{r:9.0f} {r-v:10.5f} {r-v-2*np.log(r):10.5f} {pb*r:9.5f}  ratio {(r-v)/c:.3f}")
