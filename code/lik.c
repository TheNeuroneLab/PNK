/* composite log-likelihood of the two-state model with a grid of sizes; same recursion as engine.forward.
 y[T*N] (returns net of momentum terms), ok, post: bytes; A[N*G], W[N*G]; sc[T*N]; out ll[T] (per month), optionally forecasts F,P. */
#include <math.h>
#include <stdlib.h>
void lik(int T,int N,int G,const double*y,const unsigned char*ok,const unsigned char*post,const double*A,const double*W,const double*sc,double pi0,double lam,double eta,double dl,double s2,double nu,double*llt,double*F,double*P){
  double c=1/(s2*(nu-2)),h=-(nu+1)/2,k0=lgamma((nu+1)/2)-lgamma(nu/2)-.5*log(M_PI*s2*(nu-2)),q=exp(-lam/12),r=1-exp(-eta/12);
  double*a=malloc(sizeof(double)*G),*b=malloc(sizeof(double)*G);
  for(int t=0;t<T;t++)llt[t]=0;
  for(int j=0;j<N;j++){
    for(int g=0;g<G;g++){a[g]=W[j*G+g]*(1-pi0);b[g]=W[j*G+g]*pi0;}
    for(int t=0;t<T;t++){ long i=(long)t*N+j; if(!post[i])continue; double s=sc?sc[i]:1.;
      if(F){double u=0,v=0,f=0;for(int g=0;g<G;g++){u+=a[g];v+=b[g];f+=A[j*G+g]*(a[g]+(1-dl)*b[g]);}F[i]=s*f/(u+v);P[i]=u/(u+v);}
      if(ok[i]){double z=0;for(int g=0;g<G;g++){double m=s*A[j*G+g],e=y[i]-m,d=y[i]-(1-dl)*m;a[g]*=exp(h*log1p(e*e*c));if(dl>0||b[g]>0)b[g]*=exp(h*log1p(d*d*c));z+=a[g]+b[g];}
        llt[t]+=log(z)+k0;for(int g=0;g<G;g++){a[g]/=z;b[g]/=z;}}
      for(int g=0;g<G;g++){double x=a[g]*q+b[g]*r,w=b[g]*(1-r)+a[g]*(1-q);a[g]=x;b[g]=w;}
    }}
  free(a);free(b);}
