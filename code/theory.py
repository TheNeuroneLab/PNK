"""Closed forms for the price of unobserved factor death.
Units: Sharpe drop Delta, hazard lam, rho = Delta^2/(2 lam). Costs are in units of 1/gamma.
Filter:  dp = -lam p dt + Delta p(1-p) dB,  p_0 = 1.
V(rho)=E int I p^2 dt,  C = rho - V = mutual information (nats).
"""
import numpy as np
from scipy import integrate, optimize, special

def W_of_z(z, rho):
    """V'(p) at odds z=p/(1-p): z*int_0^inf (1+s)^(-a) exp(-a z s) ds, a=1/rho  (Tricomi U)."""
    a = 1/rho
    # int_0^inf e^{-x s}(1+s)^{-a} ds = U(1, 2-a, x)= e^x x^{a-1} Gamma(1-a,x)
    x = a*z
    f = lambda s: np.exp(-x*s - a*np.log1p(s))
    v = integrate.quad(f, 0, np.inf, limit=200)[0] if x > 0 else np.inf
    return z*v

def V_filter(rho, p0=1.0):
    """Value of optimal filtering in 1/gamma units, integrating over y=log z."""
    a = 1/rho
    # V = int_0^inf ds (1+s)^(-a) g(a s), g(k)=int_0^{z0} z/(1+z)^2 e^{-kz} dz
    if p0 >= 1:
        def g(k):  # = -1 + (1+k) e^k E1(k)
            return (1+k)*special.exp1(k)*np.exp(k)-1 if k < 500 else 1/k**2-4/k**3
        h = lambda y: np.exp(y)*np.exp(-a*np.log1p(np.exp(y)))*g(a*np.exp(y))
        lo, mid, hi = -40, np.log(rho), np.log(rho)+60
        return sum(integrate.quad(h, l, u, limit=400, epsabs=1e-12, epsrel=1e-11)[0]
                   for l, u in [(lo, mid-8), (mid-8, mid), (mid, mid+8), (mid+8, hi)])
    z0 = p0/(1-p0)
    return integrate.quad(lambda z: W_of_z(z, rho)/(1+z)**2, 0, z0, limit=200)[0]

def C_filter(rho): return rho - V_filter(rho)
def kappa(rho): return V_filter(rho)/rho

# ---- one-shot exit: maximise E int_0^T I(2p-1)dt.  p(1-p)^2 G' - G/rho + (2p-1)/p = 0, G=V'
def V_stop(rho):
    """Free boundary: V(b)=0,V'(b)=0. In odds z: dG/dz = a G (1+z)/z - (2p-1)/p^2, p=z/(1+z)."""
    a = 1/rho
    # bounded solution at z->inf: G(z)= int_z^inf (u/z)^(-a) e^{-a(u-z)} (2p-1)/p^2 du ; (2p-1)/p^2=(u-1)(u+1)/u^2
    def G(z):  # substitution u = z e^y
        f = lambda y: np.exp(-a*y - a*z*np.expm1(y))*(z*np.exp(y)-np.exp(-y)/z)
        top = np.log1p(745/(a*z)); m = min(1.0, top/2); c = max(m, np.log1p(1/(a*z)))
        pts = sorted({0, m, min(c, top), top})
        return sum(integrate.quad(f, l, u, limit=300)[0] for l, u in zip(pts[:-1], pts[1:]))
    zb = optimize.brentq(G, 1e-3/np.sqrt(1+rho)/(1+np.log1p(rho)), 1.0, xtol=1e-13)
    pb = zb/(1+zb)
    # integrate V over y=log z
    h = lambda y: G(np.exp(y))*np.exp(y)/(1+np.exp(y))**2
    v = integrate.quad(h, np.log(zb), 3, limit=200)[0] + integrate.quad(h, 3, 40, limit=200)[0]
    return v, pb

def cusum(h):
    """Worst-case (Lorden) delay and ARL in information time (t*I)."""
    return h-1+np.exp(-h), np.exp(h)-h-1

if __name__ == "__main__":
    print("rho  C  kappa  V_stop/rho  p*  | log-asymptote gap")
    for r in [.01,.05,.1,.25,.5,1,2,3,5,10,20,50,100,1e3,1e4,1e5]:
        v,pb = V_stop(r); c=C_filter(r)
        print(f"{r:9.2f} {c:9.5f} {c and 1-c/r:8.4f} {v/r:8.4f} {pb:7.4f} | {c-np.log(r):9.6f}")
