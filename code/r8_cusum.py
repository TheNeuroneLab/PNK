"""Referee: total cost of a CUSUM exit, false exits included. Time in units of 2/Delta^2, so killing rate a=1/rho; loss rate 1 per unit time (units 1/gamma).
Before death S has drift -1, variance 2, reflected at 0; after death drift +1. False exit: remaining life is lost, expected value 1/a (memoryless).
v(x) solves v''-v'-a v + a f(x)=0, v'(0)=0, v(h)=1/a, f(x)=h-x-e^{-x}+e^{-h} (expected time to h after death from x)."""
import numpy as np
from scipy.special import digamma
from scipy.optimize import minimize_scalar
C=lambda r:np.log(r)+digamma(1+1/r)
def total(h,rho,parts=False):
    a=1/rho; k=np.sqrt(1+4*a); m1,m2=(1+k)/2,(1-k)/2
    # particular solution: v=A+Bx+D e^{-x}: x-coef -> B=-1; const: -B-aA+a(h+e^-h)=0 -> A=h+e^-h+1/a; e^-x: D+D-aD-a=0 -> D=a/(2-a)
    if abs(a-2)<1e-9: return total(h,rho*(1+1e-6),parts)
    A=h+np.exp(-h)+1/a; Bc=-1.; D=a/(2-a); M=np.array([[m1,m2],[np.exp(m1*h),np.exp(m2*h)]]); r=np.array([-(Bc-D),1/a-(A+Bc*h+D*np.exp(-h))]); c=np.linalg.solve(M,r); v=c.sum()+A+D
    # probability of a false exit: u''-u'-a u=0,u'(0)=0,u(h)=1
    d=np.linalg.solve(M,[0,1.]); u=d.sum(); return (v,u/a,v-u/a,u) if parts else v
best=lambda r:minimize_scalar(lambda h:total(h,r),bounds=(1e-3,30),method="bounded")
def mc(h,rho,n=40000,dt=.004,seed=0):
    g=np.random.default_rng(seed); tau=g.exponential(rho,n); S=np.zeros(n); cost=np.zeros(n); alive=np.ones(n,bool); t=0.
    while alive.any() and t<60*rho+200:
        i=np.where(alive)[0]; dr=np.where(t<tau[i],-1.,1.); S[i]=np.maximum(S[i]+dr*dt+np.sqrt(2*dt)*g.standard_normal(len(i)),0); t+=dt; cost[i[(t>tau[i])]]+=dt
        # overshoot correction for discrete monitoring
        hit=i[S[i]>=h-.5826*np.sqrt(2*dt)]; cost[hit]+=np.maximum(tau[hit]-t,0); alive[hit]=False
    return cost.mean(),cost.std()/n**.5
if __name__=="__main__":
    for r,h in [(1.87,3.),(1.87,1.2),(10,3.),(10,2.)]: print(r,h,"exact %.4f"%total(h,r),"mc %.4f (%.4f)"%mc(h,r,20000))
    print("rho  C  total(ln20) false-part delay-part P(false)  h* total* p-odds")
    for r in (.5,1,1.87,3,5,10,20,37.7,100): t=total(np.log(20),r,True); b=best(r); print("%6.2f C %.3f | ln20 %.3f = %.3f + %.3f, P %.2f | h* %.2f cost %.3f | share kept ln20 %.2f, h* %.2f, learner %.2f"%(r,C(r),*t[:3],t[3],b.x,b.fun,1-t[0]/r,1-b.fun/r,1-C(r)/r))
